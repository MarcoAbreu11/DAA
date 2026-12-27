"""MLP em PyTorch com interface sklearn — DAA 2026/27 (E3).

Segue o PL8: camadas Linear + ReLU, CrossEntropyLoss(weight=...), Adam ou SGD.
Tem fit / predict / predict_proba / classes_, por isso funciona dentro de um
Pipeline e com src.evaluate.evaluate() (que faz clone() em cada fold).

Early stopping: separa `val_fraction` do fold de TREINO (estratificado) e para
quando a loss de validação não melhora durante `patience` épocas. O fold de
avaliação nunca é visto durante o treino.

    from src.mlp import TorchMLP
    pipe = Pipeline([("pre", build_preprocessor(X, scale=True)), ("clf", TorchMLP())])

TorchMLPOrdinal usa a ordem das classes: em vez de 16 probabilidades, a rede responde a 15
perguntas "a classe é maior do que k?". Os parâmetros e o treino são os mesmos.
"""
import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch import nn


class TorchMLP(ClassifierMixin, BaseEstimator):
    def __init__(self, hidden_ratio=1.0, n_layers=1, dropout=0.0, optimizer="adam",
                 lr=1e-3, momentum=0.9, weight_decay=1e-4, batch_size=256,
                 max_epochs=200, patience=15, val_fraction=0.1,
                 class_weight="balanced", random_state=42, n_seeds=1, verbose=False):
        self.hidden_ratio = hidden_ratio    # neurónios por camada = ratio × n.º de entradas (T6: 0,5…2)
        self.n_layers = n_layers
        self.dropout = dropout
        self.optimizer = optimizer          # "adam" | "sgd"
        self.lr = lr
        self.momentum = momentum            # só para SGD
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.class_weight = class_weight    # None | "balanced"
        self.random_state = random_state
        self.n_seeds = n_seeds              # >1: treina n redes (seeds random_state+i) e faz a média das probabilidades
        self.verbose = verbose

    def _build(self, n_in, n_out):
        h = max(8, int(round(self.hidden_ratio * n_in)))
        layers, d = [], n_in
        for _ in range(self.n_layers):
            layers += [nn.Linear(d, h), nn.ReLU()]
            if self.dropout:
                layers.append(nn.Dropout(self.dropout))
            d = h
        layers.append(nn.Linear(d, n_out))
        return nn.Sequential(*layers)

    # O que muda entre o MLP normal e o ordinal (TorchMLPOrdinal): saída, loss e probabilidades
    def _n_out(self, n_classes):
        return n_classes

    def _loss(self, w, n_classes):
        return nn.CrossEntropyLoss(weight=w)

    def _to_proba(self, logits):
        return torch.softmax(logits, dim=1).numpy()

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self.models_, self.histories_ = [], []
        for i in range(self.n_seeds):
            model, hist = self._fit_one(X, y_idx, len(self.classes_), self.random_state + i)
            self.models_.append(model)
            self.histories_.append(hist)
        # a 1.ª rede (seed = random_state) é a de referência para as curvas de treino
        self.model_, self.history_ = self.models_[0], self.histories_[0]
        self.best_epoch_ = int(np.argmin(self.history_["val_loss"]))
        self.n_epochs_ = len(self.history_["val_loss"])
        return self

    def _fit_one(self, X, y_idx, n_classes, seed):
        torch.manual_seed(seed)
        np.random.seed(seed)
        X_tr, X_va, y_tr, y_va = train_test_split(
            X, y_idx, test_size=self.val_fraction, stratify=y_idx, random_state=seed)

        w = None
        if self.class_weight == "balanced":
            w = torch.tensor(compute_class_weight("balanced", classes=np.arange(n_classes), y=y_tr),
                             dtype=torch.float32)
        loss_fn = self._loss(w, n_classes)

        model = self._build(X.shape[1], self._n_out(n_classes))
        if self.optimizer == "adam":
            opt = torch.optim.Adam(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        elif self.optimizer == "sgd":
            opt = torch.optim.SGD(model.parameters(), lr=self.lr, momentum=self.momentum,
                                  weight_decay=self.weight_decay)
        else:
            raise ValueError(f"optimizer desconhecido: {self.optimizer}")

        Xt, yt = torch.from_numpy(X_tr), torch.from_numpy(y_tr).long()
        Xv, yv = torch.from_numpy(X_va), torch.from_numpy(y_va).long()
        gen = torch.Generator().manual_seed(seed)

        hist = {"train_loss": [], "val_loss": []}
        best, best_state, wait = np.inf, None, 0
        for epoch in range(self.max_epochs):
            model.train()
            perm = torch.randperm(len(Xt), generator=gen)
            tot = 0.0
            for i in range(0, len(Xt), self.batch_size):
                idx = perm[i:i + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(model(Xt[idx]), yt[idx])
                loss.backward()
                opt.step()
                tot += loss.item() * len(idx)
            model.eval()
            with torch.no_grad():
                val = loss_fn(model(Xv), yv).item()
            hist["train_loss"].append(tot / len(Xt))
            hist["val_loss"].append(val)
            if self.verbose and epoch % 10 == 0:
                print(f"  época {epoch:3d}  treino {tot / len(Xt):.4f}  val {val:.4f}")

            if val < best - 1e-4:
                best, wait = val, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
                if wait >= self.patience:
                    break

        model.load_state_dict(best_state)       # repõe os pesos da melhor época
        return model, hist

    def predict_proba(self, X):
        Xt = torch.from_numpy(np.asarray(X, dtype=np.float32))
        probs = []
        for m in self.models_:
            m.eval()
            with torch.no_grad():
                probs.append(self._to_proba(m(Xt)))
        return np.mean(probs, axis=0)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


class TorchMLPOrdinal(TorchMLP):
    """MLP ordinal cumulativo: K-1 saídas, P(y > k) para k = 0…K-2, com binary cross-entropy.

    Cada pessoa pesa o mesmo que no TorchMLP (class_weight da sua classe). As probabilidades das
    classes são as diferenças P(y > k-1) - P(y > k); antes disso força-se P(y > k) a não crescer
    com k, porque as saídas são independentes e podiam cruzar-se.
    """

    def _n_out(self, n_classes):
        return n_classes - 1

    def _loss(self, w, n_classes):
        w = torch.ones(n_classes) if w is None else w
        alvo = (torch.arange(n_classes)[:, None] > torch.arange(n_classes - 1)[None]).float()

        def loss(logits, y):
            bce = nn.functional.binary_cross_entropy_with_logits(logits, alvo[y], reduction="none")
            return (w[y] * bce.sum(1)).sum() / w[y].sum()
        return loss

    def _to_proba(self, logits):
        maior = torch.sigmoid(logits).numpy().astype(float)
        n = len(maior)
        maior = np.minimum.accumulate(np.c_[np.ones(n), maior], axis=1)
        maior = np.c_[maior, np.zeros(n)]
        p = np.maximum(maior[:, :-1] - maior[:, 1:], 1e-9)
        return p / p.sum(1, keepdims=True)
