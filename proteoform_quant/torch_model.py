"""torch_model.py — PyTorch 可微分蛋白异构体定量模型 (NB 似然).

参数:
  - theta 用 softmax 参数化（T 维 logits，自动归一化到单纯形）
  - 等价类均值 mu = total * A @ phi(theta)，其中 A = N_raw / w
  - 观测 Y ~ NB(mu, kappa)，kappa 可固定也可学习
损失:
  - 负对数似然 + 可选 Dirichlet 先验（防止低丰度塌陷）
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class ProteoformNBTorch(nn.Module):
    """单个基因（或批量基因）的 NB 可微分模型.

    参数:
      T: isoform 数量
      init_theta: 初始丰度，若 None 则均匀初始化
      fix_kappa: 固定 NB 离散参数；None 表示可学习
    """

    def __init__(
        self,
        T: int,
        init_theta: np.ndarray = None,
        fix_kappa: float = None,
    ):
        super().__init__()
        if init_theta is None:
            init_theta = np.full(T, 1.0 / T)
        # 使用 softmax 参数化，logits 初始化为 log(theta)
        logits = np.log(np.clip(init_theta, 1e-12, 1.0))
        self.logits = nn.Parameter(torch.tensor(logits, dtype=torch.float64))

        if fix_kappa is None:
            # 可学习 kappa，用 softplus 约束为正
            self.log_kappa = nn.Parameter(torch.tensor(2.0, dtype=torch.float64))
            self.kappa = lambda: torch.nn.functional.softplus(self.log_kappa) + 1e-3
        else:
            self._kappa = fix_kappa
            self.kappa = lambda: torch.tensor(self._kappa, dtype=torch.float64, device=self.logits.device)

    def get_theta(self) -> torch.Tensor:
        """返回 softmax 归一化后的 theta."""
        return torch.softmax(self.logits, dim=0)

    def _nb_loglik(self, Y: torch.Tensor, mu: torch.Tensor, kappa: torch.Tensor) -> torch.Tensor:
        """NB 负对数似然（稳定参数化）.

        NB 参数化: r = kappa, p = r / (r + mu)
        loglik = Σ [lgamma(y+r) - lgamma(r) - lgamma(y+1) + r log(p) + y log(1-p)]
        """
        r = kappa
        p = r / (r + mu + 1e-12)
        # 使用 torch.lgamma
        ll = (
            torch.lgamma(Y + r)
            - torch.lgamma(r)
            - torch.lgamma(Y + 1)
            + r * torch.log(p + 1e-12)
            + Y * torch.log1p(-p + 1e-12)
        )
        return -ll.sum()

    def forward(
        self,
        Y: torch.Tensor,
        A: torch.Tensor,
        w: torch.Tensor,
        total: float = None,
        alpha: float = 0.0,
        min_abund: float = 1e-4,
    ) -> torch.Tensor:
        """前向：返回负对数似然 + 可选先验.

        Y: M 维观测计数
        A: M×T 聚合矩阵
        w: T 维可观测肽段数
        total: 基因内总观测计数；None 时自动 sum(Y)
        alpha: Dirichlet 伪计数强度（0 表示无先验）
        min_abund: 最小丰度下限
        """
        theta = self.get_theta()
        if total is None:
            total = float(Y.sum())
        # 长度归一化 phi = w * theta / sum(w * theta)
        s = (w * theta).sum()
        phi = w * theta / (s + 1e-12)
        # 等价类期望 mu = total * A @ phi
        mu = total * (A @ phi)
        mu = torch.clamp(mu, min=1e-12)

        nll = self._nb_loglik(Y, mu, self.kappa())

        # Dirichlet 先验: 对应 EM 中的伪计数 alpha * min_abund * w
        if alpha > 0 and min_abund > 0:
            prior_conc = 1.0 + alpha * min_abund * w
            # 忽略常数项；prior_conc - 1.0 = alpha * min_abund * w > 0，惩罚边界塌陷
            prior = -torch.sum((prior_conc - 1.0) * torch.log(theta + 1e-12))
            nll = nll + prior

        return nll

    def fit(
        self,
        Y: np.ndarray,
        A: np.ndarray,
        w: np.ndarray,
        total: float = None,
        alpha: float = 0.0,
        min_abund: float = 1e-4,
        lr: float = 0.05,
        max_iter: int = 5000,
        tol: float = 1e-9,
        verbose: bool = False,
    ) -> dict:
        """用 Adam 优化 theta（和可选 kappa）.

        返回:
          dict，含 theta_hat、nll、converged、n_iter
        """
        Y_t = torch.tensor(Y, dtype=torch.float64)
        A_t = torch.tensor(A, dtype=torch.float64)
        w_t = torch.tensor(w, dtype=torch.float64)

        optimizer = optim.Adam(self.parameters(), lr=lr)

        prev_loss = float("inf")
        loss_val = float("nan")
        converged = False
        n_iter = 0
        for i in range(max_iter):
            n_iter = i
            optimizer.zero_grad()
            loss = self.forward(Y_t, A_t, w_t, total=total, alpha=alpha, min_abund=min_abund)
            loss.backward()
            optimizer.step()

            loss_val = float(loss.detach().cpu().numpy())
            if abs(prev_loss - loss_val) < tol:
                converged = True
                if verbose:
                    print(f"[iter {i}] loss={loss_val:.6e}, converged")
                break
            prev_loss = loss_val
            if verbose and (i % 500 == 0):
                print(f"[iter {i}] loss={loss_val:.6e}")

        theta_hat = self.get_theta().detach().cpu().numpy()
        return {
            "theta_hat": theta_hat,
            "nll": loss_val,
            "converged": converged,
            "n_iter": n_iter,
        }


class ProteoformMultinomialTorch(nn.Module):
    """Multinomial 可微分模型，与 EM 似然直接对应.

    用于与 EM 实现数值对拍，以及作为 NB 的简化基线。
    """

    def __init__(self, T: int, init_theta: np.ndarray = None):
        super().__init__()
        if init_theta is None:
            init_theta = np.full(T, 1.0 / T)
        logits = np.log(np.clip(init_theta, 1e-12, 1.0))
        self.logits = nn.Parameter(torch.tensor(logits, dtype=torch.float64))

    def get_theta(self) -> torch.Tensor:
        return torch.softmax(self.logits, dim=0)

    def forward(
        self,
        Y: torch.Tensor,
        A: torch.Tensor,
        w: torch.Tensor,
        total: float = None,
        alpha: float = 0.0,
        min_abund: float = 1e-4,
    ) -> torch.Tensor:
        theta = self.get_theta()
        s = (w * theta).sum()
        phi = w * theta / (s + 1e-12)
        p = A @ phi
        p = p / (p.sum() + 1e-12)
        # 负 Multinomial loglik: -log Multinom(Y | total, p)
        nll = -torch.sum(Y * torch.log(p + 1e-12))
        if alpha > 0 and min_abund > 0:
            prior_weight = alpha * min_abund * w
            nll = nll - torch.sum(prior_weight * torch.log(phi + 1e-12))
        return nll

    def fit(
        self,
        Y: np.ndarray,
        A: np.ndarray,
        w: np.ndarray,
        total: float = None,
        alpha: float = 0.0,
        min_abund: float = 1e-4,
        lr: float = 0.05,
        max_iter: int = 5000,
        tol: float = 1e-9,
        verbose: bool = False,
    ) -> dict:
        Y_t = torch.tensor(Y, dtype=torch.float64)
        A_t = torch.tensor(A, dtype=torch.float64)
        w_t = torch.tensor(w, dtype=torch.float64)

        optimizer = optim.Adam(self.parameters(), lr=lr)
        prev_loss = float("inf")
        loss_val = float("nan")
        converged = False
        n_iter = 0
        for i in range(max_iter):
            n_iter = i
            optimizer.zero_grad()
            loss = self.forward(Y_t, A_t, w_t, total=total, alpha=alpha, min_abund=min_abund)
            loss.backward()
            optimizer.step()
            loss_val = float(loss.detach().cpu().numpy())
            if abs(prev_loss - loss_val) < tol:
                converged = True
                break
            prev_loss = loss_val
            if verbose and (i % 500 == 0):
                print(f"[iter {i}] loss={loss_val:.6e}")

        return {
            "theta_hat": self.get_theta().detach().cpu().numpy(),
            "nll": loss_val,
            "converged": converged,
            "n_iter": n_iter,
        }
