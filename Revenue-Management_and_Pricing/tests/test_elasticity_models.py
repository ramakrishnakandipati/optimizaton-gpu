import copy

import numpy as np
import pytest

from src.models.elasticity_forecaster import MODEL_NAMES
from src.utils import gpu_manager as gm


@pytest.mark.parametrize("model", MODEL_NAMES)
def test_demand_is_non_increasing_in_price(pipe, model):
    frame = pipe.data.future.iloc[:600]
    f = pipe.forecaster
    curves = []
    for mult in np.linspace(0.6, 1.6, 11):
        if model == "pytorch_monotonic_nn":
            alpha, eps = f._nn_params(frame)
            assert (alpha > 0).all() and (eps > 0).all()
            curves.append(alpha * mult ** (-eps))
        else:
            predict = f._predict_xgb if model == "xgboost_monotonic" else f._predict_dml
            curves.append(predict(frame.assign(price=frame.ref_price * mult)))
    assert np.diff(np.array(curves), axis=0).max() <= 1e-4


def test_debiased_elasticities_recover_ground_truth(pipe):
    t = pipe.forecaster.elasticity_table
    naive = np.abs(t.naive_elasticity - t.true_elasticity).mean()
    for column in ("dml_elasticity", "nn_elasticity"):
        error = np.abs(t[column] - t.true_elasticity).mean()
        assert error < 0.3, column
        assert error < naive / 4, column


@pytest.mark.skipif(not gm.cuda_available(), reason="needs CUDA")
def test_gpu_cpu_inference_parity(pipe):
    frame = pipe.data.future.iloc[:400]
    f = pipe.forecaster
    alpha_gpu, eps_gpu = f._nn_params(frame)
    cpu_net = copy.deepcopy(f.nn).cpu()
    import torch

    from src.models.elasticity_forecaster import _design

    with torch.no_grad():
        log_a, eps = cpu_net(torch.tensor(_design(frame, 4, 3, f.n_buckets)))
    np.testing.assert_allclose(np.exp(log_a.numpy()), alpha_gpu, rtol=1e-4)
    np.testing.assert_allclose(eps.numpy(), eps_gpu, rtol=1e-4)

    gpu = f._predict_xgb(frame.assign(price=frame.ref_price))
    f.xgb.set_params(device="cpu")
    cpu = f.xgb.predict(frame.assign(price=frame.ref_price)[
        ["room_idx", "segment_idx", "lead_bucket", "dow", "month", "doy", "season", "event", "comp_price",
         "ref_price", "price"]].to_numpy(np.float32))
    f.xgb.set_params(device="cuda")
    np.testing.assert_allclose(cpu, gpu, rtol=1e-4)
