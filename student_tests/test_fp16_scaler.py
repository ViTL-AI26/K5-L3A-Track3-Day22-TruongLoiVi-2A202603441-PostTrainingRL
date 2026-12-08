"""Regression coverage for the T4 FP16 GradScaler initialization patch."""

from types import SimpleNamespace

from rlvr.fp16_scaler import FP16_INITIAL_LOSS_SCALE, install_accelerate_fp16_scaler_patch


def test_installs_safe_default_without_overriding_explicit_scale():
    calls = []

    def original(*args, **kwargs):
        calls.append((args, kwargs.copy()))
        return kwargs

    module = SimpleNamespace(get_grad_scaler=original)
    assert install_accelerate_fp16_scaler_patch(module)
    assert module.get_grad_scaler("single_gpu") == {"init_scale": FP16_INITIAL_LOSS_SCALE}
    assert module.get_grad_scaler("single_gpu", init_scale=128.0) == {"init_scale": 128.0}
    assert calls == [
        (("single_gpu",), {"init_scale": FP16_INITIAL_LOSS_SCALE}),
        (("single_gpu",), {"init_scale": 128.0}),
    ]


def test_install_is_idempotent_and_does_not_wrap_twice():
    module = SimpleNamespace(get_grad_scaler=lambda **kwargs: kwargs)
    assert install_accelerate_fp16_scaler_patch(module)
    wrapped = module.get_grad_scaler
    assert not install_accelerate_fp16_scaler_patch(module)
    assert module.get_grad_scaler is wrapped
