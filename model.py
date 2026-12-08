from typing import Tuple
import torch
import torch.nn as nn


class ECGCnn1D(nn.Module):
    """
    Compact 1D Convolutional Neural Network for 5-class AAMI ECG beat classification.
    Input shape:  (batch_size, 1, seq_len)  [default seq_len = 252]
    Output shape: (batch_size, num_classes) [default num_classes = 5]
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 5,
        seq_len: int = 252,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()

        # Multi-scale first stage: capture sharp QRS (k=9) and broader wave context (k=21)
        self.branch_local = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=9, padding=4, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )
        self.branch_broad = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=21, padding=10, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )

        # Deeper 1D conv blocks after concatenating multi-scale features (64 channels)
        self.conv_blocks = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(128, 128, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(8),
        )

        flat_dim = 128 * 8
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(flat_dim, 128),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, num_classes),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f_local = self.branch_local(x)
        f_broad = self.branch_broad(x)
        feat = torch.cat([f_local, f_broad], dim=1)
        feat = self.conv_blocks(feat)
        logits = self.classifier(feat)
        return logits


def build_model(
    num_classes: int = 5,
    seq_len: int = 252,
    dropout: float = 0.3,
    device: str | torch.device | None = None,
) -> Tuple[ECGCnn1D, torch.device]:
    """Instantiate ECGCnn1D and place it on CUDA if available (or requested)."""
    if device is None:
        target_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        target_device = torch.device(device)

    model = ECGCnn1D(
        in_channels=1,
        num_classes=num_classes,
        seq_len=seq_len,
        dropout=dropout,
    ).to(target_device)
    return model, target_device


if __name__ == "__main__":
    model, dev = build_model(num_classes=5, seq_len=252)
    dummy = torch.randn(32, 1, 252, device=dev)
    with torch.amp.autocast(device_type=dev.type, enabled=(dev.type == "cuda")):
        out = model(dummy)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Device: {dev} | Output shape: {out.shape} | Trainable params: {param_count:,}")