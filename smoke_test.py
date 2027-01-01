"""Check ResNet classifier modes without data or pretrained weight downloads."""
import torch
from train_model import build_model

def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    for mode in ("from_scratch", "feature_extraction", "fine_tuning"):
        model = build_model(5, mode, pretrained=False)
        model.eval()
        logits = model(torch.randn(2, 3, 64, 64))
        assert logits.shape == (2, 5)
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1]))
        loss.backward()
        assert torch.isfinite(loss)
        assert model.fc.weight.grad is not None
        if mode == "feature_extraction":
            assert all(p.grad is None for name, p in model.named_parameters()
                       if not name.startswith("fc."))
        else:
            assert model.conv1.weight.grad is not None
        print(f"Passed: {mode}")

if __name__ == "__main__":
    main()
