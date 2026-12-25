"""Engine factory for eval/spec_decode.py."""


def create_engine(*, model, mode, engine_kwargs, method_options):
    """Return an iLLM engine with speculation explicitly enabled or disabled.

    The benchmark passes common settings in engine_kwargs and method-specific
    JSON in method_options, such as the draft checkpoint and draft length. Do
    not pass unknown options to the LLM constructor: it silently ignores keywords not declared in Config.
    """
    if mode == "baseline":
        if method_options:
            raise ValueError("the baseline adapter accepts no method options")
        from illm import LLM
        return LLM(model, **engine_kwargs)
    if mode != "speculative":
        raise ValueError(f"unknown benchmark mode: {mode}")
    from illm.engine.speculative import SpeculativeEngine
    return SpeculativeEngine(model, **method_options, **engine_kwargs)
