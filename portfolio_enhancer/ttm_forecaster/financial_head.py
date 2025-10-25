# portfolio_enhancer/ttm_forecaster/financial_head.py
"""
Custom financial prediction head for TTM backbone.
Outputs: expected return, volatility, and quantiles (p10, p50, p90).
"""

import torch
import torch.nn as nn
from typing import Dict, Tuple


class FinancialHead(nn.Module):
    """
    Asset-specific prediction heads for financial forecasting.

    Architecture:
        - Separate MLP per asset
        - Outputs: [expected_return, volatility, p10, p50, p90]
        - Handles uncertainty quantification
    """

    def __init__(
            self,
            d_model: int = 512,
            n_assets: int = 4,
            hidden_dims: list = [256, 128],
            dropout: float = 0.2,
            n_outputs: int = 5
    ):
        """
        Args:
            d_model: TTM backbone output dimension
            n_assets: Number of assets (4: Equities, Gold, REITs, Bitcoin)
            hidden_dims: Hidden layer dimensions [256, 128]
            dropout: Dropout probability
            n_outputs: Number of outputs per asset (5: return, vol, p10, p50, p90)
        """
        super().__init__()

        self.n_assets = n_assets
        self.n_outputs = n_outputs

        # Create separate prediction head for each asset
        self.asset_heads = nn.ModuleList()

        for i in range(n_assets):
            layers = []

            # Input layer
            layers.append(nn.Linear(d_model, hidden_dims[0]))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))

            # Hidden layers
            for j in range(len(hidden_dims) - 1):
                layers.append(nn.Linear(hidden_dims[j], hidden_dims[j + 1]))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(dropout / 2))  # Less dropout in deeper layers

            # Output layer
            layers.append(nn.Linear(hidden_dims[-1], n_outputs))

            self.asset_heads.append(nn.Sequential(*layers))

        # Optional: Regime classification head (auxiliary task)
        self.regime_classifier = nn.Sequential(
            nn.Linear(d_model * n_assets, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 3)  # 3 regimes: risk_on, neutral, risk_off
        )

    def forward(self, ttm_output: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through financial heads.

        Args:
            ttm_output: TTM backbone output [batch_size, n_assets, d_model]

        Returns:
            predictions: [batch_size, n_assets, n_outputs]
            regime_logits: [batch_size, 3]
        """
        batch_size = ttm_output.size(0)

        # Asset-specific predictions
        predictions = []

        for i in range(self.n_assets):
            asset_output = ttm_output[:, i, :]  # [batch_size, d_model]
            asset_pred = self.asset_heads[i](asset_output)  # [batch_size, n_outputs]
            predictions.append(asset_pred)

        predictions = torch.stack(predictions, dim=1)  # [batch_size, n_assets, n_outputs]

        # Enforce constraints on outputs
        predictions = self._apply_financial_constraints(predictions)

        # Regime classification (optional auxiliary task)
        ttm_flat = ttm_output.reshape(batch_size, -1)  # [batch_size, n_assets * d_model]
        regime_logits = self.regime_classifier(ttm_flat)  # [batch_size, 3]

        return predictions, regime_logits

    def _apply_financial_constraints(self, predictions: torch.Tensor) -> torch.Tensor:
        """
        Apply financial constraints to predictions.

        Constraints:
            - Returns: clip to [-50%, +100%] (realistic bounds)
            - Volatility: clip to [0%, 200%] and apply softplus
            - Quantiles: ensure p10 < p50 < p90

        Args:
            predictions: [batch_size, n_assets, 5]

        Returns:
            constrained_predictions: [batch_size, n_assets, 5]
        """
        # Split predictions
        returns = predictions[:, :, 0:1]  # [batch, assets, 1]
        vol = predictions[:, :, 1:2]
        p10 = predictions[:, :, 2:3]
        p50 = predictions[:, :, 3:4]
        p90 = predictions[:, :, 4:5]

        # Clip returns to reasonable bounds
        returns = torch.clamp(returns, min=-0.5, max=1.0)  # -50% to +100%

        # Volatility must be positive (use softplus)
        vol = torch.nn.functional.softplus(vol)
        vol = torch.clamp(vol, min=0.0, max=2.0)  # 0% to 200%

        # Ensure quantile ordering: p10 < p50 < p90
        # Method: use cumulative approach
        p10 = torch.clamp(p10, min=-0.5, max=0.5)
        p50 = p10 + torch.nn.functional.softplus(p50 - p10)
        p90 = p50 + torch.nn.functional.softplus(p90 - p50)

        # Concatenate back
        constrained = torch.cat([returns, vol, p10, p50, p90], dim=2)

        return constrained

    def get_prediction_dict(self, predictions: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Convert predictions tensor to dictionary format.

        Args:
            predictions: [batch_size, n_assets, 5]

        Returns:
            Dictionary with keys: 'returns', 'volatility', 'p10', 'p50', 'p90'
        """
        return {
            'expected_return': predictions[:, :, 0],  # [batch, assets]
            'volatility': predictions[:, :, 1],
            'p10': predictions[:, :, 2],
            'p50': predictions[:, :, 3],
            'p90': predictions[:, :, 4]
        }


class MultiObjectiveLoss(nn.Module):
    """
    Multi-objective loss for financial forecasting.

    Components:
        1. Return prediction loss (MSE)
        2. Quantile loss (pinball loss)
        3. Sharpe ratio loss (optional)
        4. Regime classification loss (cross-entropy)
    """

    def __init__(
            self,
            weight_return: float = 0.4,
            weight_quantile: float = 0.3,
            weight_sharpe: float = 0.2,
            weight_regime: float = 0.1
    ):
        """
        Args:
            weight_return: Weight for return MSE loss
            weight_quantile: Weight for quantile loss
            weight_sharpe: Weight for Sharpe ratio loss
            weight_regime: Weight for regime classification loss
        """
        super().__init__()

        self.weight_return = weight_return
        self.weight_quantile = weight_quantile
        self.weight_sharpe = weight_sharpe
        self.weight_regime = weight_regime

        self.mse = nn.MSELoss()
        self.ce = nn.CrossEntropyLoss()

    def forward(
            self,
            predictions: torch.Tensor,
            regime_logits: torch.Tensor,
            targets: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute multi-objective loss.

        Args:
            predictions: [batch_size, n_assets, 5]
            regime_logits: [batch_size, 3]
            targets: Dictionary with:
                - 'returns': [batch_size, n_assets]
                - 'regime': [batch_size] (integer labels)
                - Optional: 'realized_sharpe': [batch_size, n_assets]

        Returns:
            total_loss: Weighted combination of all losses
            loss_dict: Dictionary of individual loss components
        """
        batch_size, n_assets, _ = predictions.shape

        # Extract predictions
        pred_returns = predictions[:, :, 0]  # [batch, assets]
        pred_p10 = predictions[:, :, 2]
        pred_p50 = predictions[:, :, 3]
        pred_p90 = predictions[:, :, 4]

        # 1. Return prediction loss (MSE)
        target_returns = targets['returns']  # [batch, assets]
        loss_return = self.mse(pred_returns, target_returns)

        # 2. Quantile loss (pinball loss)
        loss_quantile = self._quantile_loss(
            pred_p10, pred_p50, pred_p90,
            target_returns,
            quantiles=[0.1, 0.5, 0.9]
        )

        # 3. Sharpe ratio loss (optional, if target Sharpe available)
        if 'realized_sharpe' in targets:
            loss_sharpe = self._sharpe_loss(predictions, targets)
        else:
            loss_sharpe = torch.tensor(0.0, device=predictions.device)

        # 4. Regime classification loss
        if 'regime' in targets:
            target_regime = targets['regime'].long()  # [batch]
            loss_regime = self.ce(regime_logits, target_regime)
        else:
            loss_regime = torch.tensor(0.0, device=predictions.device)

        # Total weighted loss
        total_loss = (
                self.weight_return * loss_return +
                self.weight_quantile * loss_quantile +
                self.weight_sharpe * loss_sharpe +
                self.weight_regime * loss_regime
        )

        # Loss components for logging
        loss_dict = {
            'total': total_loss.item(),
            'return': loss_return.item(),
            'quantile': loss_quantile.item(),
            'sharpe': loss_sharpe.item() if isinstance(loss_sharpe, torch.Tensor) else 0.0,
            'regime': loss_regime.item() if isinstance(loss_regime, torch.Tensor) else 0.0
        }

        return total_loss, loss_dict

    def _quantile_loss(
            self,
            pred_p10: torch.Tensor,
            pred_p50: torch.Tensor,
            pred_p90: torch.Tensor,
            targets: torch.Tensor,
            quantiles: list = [0.1, 0.5, 0.9]
    ) -> torch.Tensor:
        """
        Pinball loss for quantile regression.

        L(y, q_tau) = max(tau * (y - q_tau), (tau - 1) * (y - q_tau))
        """
        predictions = torch.stack([pred_p10, pred_p50, pred_p90], dim=-1)  # [batch, assets, 3]
        targets_expanded = targets.unsqueeze(-1).expand_as(predictions)  # [batch, assets, 3]

        errors = targets_expanded - predictions  # [batch, assets, 3]

        # Pinball loss for each quantile
        losses = []
        for i, tau in enumerate(quantiles):
            error = errors[:, :, i]
            loss = torch.max(tau * error, (tau - 1) * error)
            losses.append(loss.mean())

        return sum(losses) / len(losses)

    def _sharpe_loss(
            self,
            predictions: torch.Tensor,
            targets: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """
        Optional: Penalize poor Sharpe ratio predictions.
        """
        pred_returns = predictions[:, :, 0]
        pred_vol = predictions[:, :, 1]

        pred_sharpe = pred_returns / (pred_vol + 1e-8)
        target_sharpe = targets['realized_sharpe']

        return self.mse(pred_sharpe, target_sharpe)
