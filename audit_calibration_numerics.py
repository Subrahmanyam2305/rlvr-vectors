"""Check frozen adapter/merged loss and exact saved-checkpoint provenance.

This is a post-confirmation numerical audit on development data. It never
reselects coefficients, changes the method, or evaluates new test candidates.
"""
import gc
import json
import math
import os

import torch
from safetensors import safe_open

from transfer_calibration import (
    OUT, DATA, attach, coefficients, completion_loss, encode_training, load_model,
    merge_adapters, set_coefficients, write_json,
)


def initial_gradient(model, adapters, encoded, selected):
    """Measure local task sensitivity at the identical zero-update model."""
    model.eval()
    model.zero_grad(set_to_none=True)
    losses = []
    for item in encoded:
        loss = model(**item, use_cache=False).loss
        losses.append(float(loss.detach()))
        (loss / len(encoded)).backward()
    gradient = {name: float(a.coefficient.grad) for name, a in adapters.items()}
    if not all(math.isfinite(g) for g in gradient.values()):
        raise FloatingPointError("Non-finite development gradient diagnostic")
    norm = math.sqrt(sum(g*g for g in gradient.values()))
    selected_norm = math.sqrt(sum(c*c for c in selected.values()))
    dot = sum(gradient[name]*selected[name] for name in gradient)
    basis_norm = {name: a.sigma*float(a.u.float().norm())*float(a.v.float().norm())
                  for name, a in adapters.items()}
    unit_gradient = {name: gradient[name]/basis_norm[name] for name in gradient}
    projection_norm = math.sqrt(sum(g*g for g in unit_gradient.values()))
    selected_weight_norm = math.sqrt(sum((selected[name]*basis_norm[name])**2 for name in gradient))
    model.zero_grad(set_to_none=True)
    return {
        "zero_coefficient_dev_nll": sum(losses)/len(losses),
        "gradient_l2_norm": norm,
        "gradient_mean_absolute": sum(abs(g) for g in gradient.values())/len(gradient),
        "derivative_along_all_ones": sum(gradient.values()),
        "first_order_loss_change_along_selected_coefficients": dot,
        "selected_cosine_with_initial_descent": -dot/(norm*selected_norm) if norm*selected_norm else None,
        "unit_frobenius_projected_gradient_norm": projection_norm,
        "selected_intended_weight_frobenius_norm": selected_weight_norm,
        "selected_weight_space_descent_cosine": -dot/(projection_norm*selected_weight_norm)
                                               if projection_norm*selected_weight_norm else None,
        "unit_frobenius_per_projection_gradient": unit_gradient,
        "per_projection_gradient": gradient,
        "scope": "Development-only local sensitivity at coefficient zero; first-order diagnostics do not establish behavioral or causal transfer.",
    }


def main():
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("Export HF_TOKEN before running scripts")
    for mode in ("baseline", "svd", "random", "fixed"):
        if not (OUT / f"fresh_test_{mode}_vllm/result.json").exists():
            raise RuntimeError("Wait until all confirmation arms complete")
    torch.set_num_threads(2)
    records = json.loads((DATA / "dev_loss.json").read_text())
    audit = {}
    for mode in ("svd", "random", "fixed"):
        model, tok, revision = load_model()
        encoded = encode_training(tok, records)
        assert len(encoded) == 64
        if mode == "svd":
            audit["baseline_dev_nll"] = completion_loss(model, encoded)
        adapters = attach(model, random_basis=(mode == "random"))
        fit = (json.loads((OUT / f"fit_{mode}.json").read_text())
               if mode != "fixed" else None)
        selected = fit["selected"]["coefficients"] if fit else 1.
        gradient = initial_gradient(model, adapters, encoded, selected) if fit else None
        set_coefficients(adapters, selected)
        if fit:
            assert coefficients(adapters) == selected
        adapter_nll = completion_loss(model, encoded)
        merge_adapters(model, adapters)
        merged_nll = completion_loss(model, encoded)
        state = model.state_dict()
        checked = []
        for path in sorted((OUT / f"merged_{mode}").glob("*.safetensors")):
            with safe_open(str(path), framework="pt", device="cpu") as sf:
                for key in sf.keys():
                    assert torch.equal(sf.get_tensor(key), state[key].detach().cpu()), (mode, key)
                    checked.append(key)
        expected = set(dict(model.named_parameters()))
        assert expected == set(checked), (expected-set(checked), set(checked)-expected)
        assert model.config.tie_word_embeddings
        assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
        audit[mode] = {
            "target_revision": revision, "n_dev": len(encoded),
            "adapter_dev_nll": adapter_nll, "merged_dev_nll": merged_nll,
            "merge_nll_change": merged_nll-adapter_nll,
            "fit_record_dev_nll": fit["selected"]["dev_loss"] if fit else None,
            "all_saved_tensors_exactly_match_reconstructed_intervention": True,
            "n_saved_tensors_verified": len(checked), "tied_head_preserved": True,
            "initial_gradient": gradient,
        }
        print(mode, json.dumps({k: v for k, v in audit[mode].items() if k != "initial_gradient"}), flush=True)
        del model, tok, encoded, adapters, state
        gc.collect()
        torch.cuda.empty_cache()
    audit["scope"] = "Development-only numerical audit after all fixed test arms completed; coefficients and test configuration unchanged. FP16 merging need not equal the adapter path numerically."
    write_json(OUT / "calibration_numerics_audit.json", audit)


if __name__ == "__main__":
    main()
