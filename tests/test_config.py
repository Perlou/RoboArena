import tomllib

import pytest

from roboarena.config import Config, dump_toml, load_config
from roboarena.core.errors import ConfigError

from .conftest import QUICK


def test_defaults():
    cfg = load_config()
    assert cfg == Config()
    assert cfg.task.name == "pusht"


def test_file_then_overrides(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text('seed = 3\n[task]\nname = "toy"\n[eval]\nn_inits = 4\n')
    cfg = load_config(path, ["eval.n_inits=7", "eval.suite=held-out", "seed=9"])
    assert (cfg.seed, cfg.task.name, cfg.eval.n_inits, cfg.eval.suite) == (9, "toy", 7, "held-out")
    assert cfg.eval.batch == Config().eval.batch  # 没提到的项保持默认


@pytest.mark.parametrize(
    "content, message",
    [
        ("sed = 1\n", "未知的配置项：sed"),
        ("[eval]\nmax_step = 5\n", "未知的配置项：eval.max_step"),
        ('[eval]\nn_inits = "many"\n', "eval.n_inits 应为 int"),
        ("[eval]\nn_inits = true\n", "eval.n_inits 应为 int"),
        ("eval = 3\n", "eval 应为一个表"),
        ("seed = \n", "不是合法的 TOML"),
    ],
)
def test_bad_files_are_rejected(tmp_path, content, message):
    path = tmp_path / "c.toml"
    path.write_text(content)
    with pytest.raises(ConfigError, match=message):
        load_config(path)


def test_bad_overrides_are_rejected():
    with pytest.raises(ConfigError, match="未知的配置项：eval.nope"):
        load_config(overrides=["eval.nope=1"])
    with pytest.raises(ConfigError, match="键=值"):
        load_config(overrides=["eval.n_inits"])
    with pytest.raises(ConfigError, match="找不到配置文件"):
        load_config("no-such-file.toml")


def test_list_values(tmp_path):
    cfg = load_config(
        overrides=["policy.snapshots=[10, 20]", "zoo.exec_noise=[0.1, 1]", 'data.rollouts=["zoo"]']
    )
    assert (
        cfg.policy.snapshots == [10, 20] and cfg.zoo.exec_noise == [0.1, 1.0] and cfg.data.rollouts == ["zoo"]
    )
    assert all(type(x) is float for x in cfg.zoo.exec_noise)
    with pytest.raises(ConfigError, match=r"policy.snapshots\[1\] 应为 int"):
        load_config(overrides=['policy.snapshots=[1, "x"]'])
    with pytest.raises(ConfigError, match="应为列表"):
        load_config(overrides=["policy.snapshots=3"])


def test_toml_round_trip():
    cfg = load_config(
        overrides=['workspace.root="a \\"quoted\\" dir"', "eval.max_steps=12", "policy.snapshots=[5, 9]"]
    )
    again = Config()
    from roboarena.config import _apply

    _apply(again, tomllib.loads(cfg.to_toml()))
    assert again == cfg


def test_dump_toml_nested_tables():
    text = dump_toml({"a": 1, "t": {"b": 2.5, "u": {"c": [1, "x"], "d": False}}})
    assert tomllib.loads(text) == {"a": 1, "t": {"b": 2.5, "u": {"c": [1, "x"], "d": False}}}


def test_digest_changes_with_content():
    assert load_config().digest() == load_config().digest()
    assert load_config().digest() != load_config(overrides=["seed=1"]).digest()


def test_quick_env_selects_quick_config(monkeypatch):
    monkeypatch.setenv("ROBOARENA_QUICK", "1")
    monkeypatch.setenv("ROBOARENA_CONFIG_DIR", str(QUICK.parent))
    assert load_config().task.name == "toy"
    monkeypatch.setenv("ROBOARENA_QUICK", "0")
    assert load_config().task.name == "pusht"


def test_llm_models_are_a_table_of_tables(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text(
        '[llm]\ndefault = "big"\nfallback = "small"\nretries = 0\n'
        '[llm.models.big]\nbase_url = "http://127.0.0.1:1/v1"\nmodel = "m-big"\nprice_in = 2\n'
        '[llm.models.small]\nbase_url = "http://127.0.0.1:1/v1"\nmodel = "m-small"\n'
    )
    cfg = load_config(path, ['llm.models.small.model="m-tiny"', 'llm.models.extra.model="m-x"'])
    assert (cfg.llm.default, cfg.llm.fallback, cfg.llm.retries) == ("big", "small", 0)
    assert cfg.llm.models["big"].model == "m-big" and cfg.llm.models["big"].price_in == 2.0
    assert cfg.llm.models["small"].model == "m-tiny"  # 覆盖项只改提到的那一项
    assert cfg.llm.models["small"].base_url == "http://127.0.0.1:1/v1"
    assert cfg.llm.models["extra"].backend == "openai"  # 新名称用默认值补齐

    again = Config()
    from roboarena.config import _apply

    _apply(again, tomllib.loads(cfg.to_toml()))
    assert again == cfg


def test_default_llm_models_point_at_the_local_server():
    llm = Config().llm
    assert llm.default in llm.models and llm.fallback == ""
    assert all(
        m.base_url.startswith("http://127.0.0.1:") and m.api_key_env == "" for m in llm.models.values()
    )


@pytest.mark.parametrize(
    "overrides, message",
    [
        (['llm.default="nope"'], "llm.default 指的模型 nope 没有在 llm.models 里定义"),
        (['llm.fallback="nope"'], "llm.fallback 指的模型 nope 没有在 llm.models 里定义"),
        (["llm.models.big.modle=1"], "未知的配置项：llm.models.big.modle"),
        (["llm.models.big=3"], "llm.models.big 应为一个表"),
        (["llm.models=3"], "llm.models 应为一个表"),
        (['llm.models.big.backend="grpc"'], "llm.models.big.backend 应为 openai"),
        (["llm.retries=-1"], "llm.retries 不能是负数"),
        (["llm.timeout_s=0"], "llm.timeout_s 应大于 0"),
        (['llm.models.a:b.model="x"'], "llm.models 里的名称 a:b 只能由字母、数字、下划线、连字符组成"),
    ],
)
def test_bad_llm_settings_are_rejected(overrides, message):
    with pytest.raises(ConfigError, match=message):
        load_config(overrides=overrides)


def test_default_models_use_the_raw_backend_with_the_projects_own_rendering():
    llm = Config().llm
    assert {name: (m.backend, m.base_url, m.model, m.assistant_prefix) for name, m in llm.models.items()} == {
        "qwen7b": ("ollama", "http://127.0.0.1:11434", "qwen2.5:7b", ""),
        "qwen08b": ("ollama", "http://127.0.0.1:11434", "qwen3.5:0.8b", "<think>\n"),  # 带思考的模型
    }
    assert {m.num_ctx for m in llm.models.values()} == {8192}  # 显式给，不依赖服务的默认值（4096）
    with pytest.raises(ConfigError, match="llm.models.qwen7b.num_ctx 不能是负数"):
        load_config(overrides=["llm.models.qwen7b.num_ctx=-1"])


def test_backends_are_checked_and_the_prefix_round_trips(tmp_path):
    cfg = load_config(
        overrides=['llm.models.x.backend="ollama"', 'llm.models.x.assistant_prefix="<think>\\n"']
    )
    assert cfg.llm.models["x"].assistant_prefix == "<think>\n"
    again = Config()
    from roboarena.config import _apply

    _apply(again, tomllib.loads(cfg.to_toml()))
    assert again == cfg  # 带换行的字符串写成 TOML 再读回来不变
    with pytest.raises(ConfigError, match="backend 应为 openai、ollama 之一，实际是 'grpc'"):
        load_config(overrides=['llm.models.x.backend="grpc"'])


def test_agent_limits_have_defaults_and_are_validated():
    agent = Config().agent
    assert (agent.max_steps, agent.max_tool_calls, agent.verify) == (8, 12, True)
    assert agent.context_tokens < min(
        m.num_ctx for m in Config().llm.models.values()
    )  # 预算要小于模型的上下文
    for key in (
        "max_steps",
        "max_tool_calls",
        "max_tokens",
        "answer_tokens",
        "context_tokens",
        "observation_chars",
    ):
        with pytest.raises(ConfigError, match=f"agent.{key} 应大于 0"):
            load_config(overrides=[f"agent.{key}=0"])
    with pytest.raises(ConfigError, match="agent.max_seconds 应大于 0"):
        load_config(overrides=["agent.max_seconds=0"])


def test_serve_config_defaults_and_validation():
    serve = Config().serve
    assert (serve.host, serve.port, serve.auth) == ("127.0.0.1", 8000, "off")
    assert serve.jobs_rate_limit > 0 and serve.max_teleop_sessions > 0
    for override, msg in [
        ('serve.auth="basic"', "serve.auth 应为 off、on 之一"),
        ("serve.port=0", "serve.port 应在 1 到 65535 之间"),
        ("serve.port=70000", "serve.port 应在 1 到 65535 之间"),
        ("serve.jobs_rate_limit=0", "serve.jobs_rate_limit 应大于 0"),
        ("serve.jobs_rate_window_s=0", "serve.jobs_rate_window_s 应大于 0"),
        ("serve.max_teleop_sessions=0", "serve.max_teleop_sessions 应大于 0"),
    ]:
        with pytest.raises(ConfigError, match=msg):
            load_config(overrides=[override])


def test_worldmodel_config_defaults_and_validation():
    wm = Config().worldmodel
    assert (wm.backend, wm.context_frames, wm.rollout_steps) == ("latent", 4, 4)
    assert (wm.latent_noise_std, wm.use_success_head, wm.diffusion_steps, wm.sample_steps) == (
        0.0,
        False,
        20,
        4,
    )
    diff_cfg = load_config(
        overrides=[
            'worldmodel.backend="diffusion"',
            "worldmodel.latent_noise_std=0.05",
            "worldmodel.use_success_head=true",
            "worldmodel.diffusion_steps=16",
            "worldmodel.sample_steps=4",
        ]
    )
    assert diff_cfg.worldmodel.backend == "diffusion"
    assert diff_cfg.worldmodel.use_success_head is True
    for override, msg in [
        ('worldmodel.backend="vqgan"', "worldmodel.backend 应为"),
        ("worldmodel.context_frames=0", "worldmodel.context_frames 应大于 0"),
        ("worldmodel.d_model=101", "必须能被 n_heads"),
        ("worldmodel.n_heads=5", "必须能被 n_heads"),
        ("worldmodel.lr=0", "worldmodel.lr 与 grad_clip 应大于 0"),
        ("worldmodel.high_progress_prob=1.5", "worldmodel.high_progress_prob 应在"),
        ("worldmodel.latent_noise_std=-0.1", "worldmodel.latent_noise_std 不能是负数"),
        ("worldmodel.diffusion_steps=0", "worldmodel.sample_steps"),
        ("worldmodel.sample_steps=25", "worldmodel.sample_steps"),
    ]:
        with pytest.raises(ConfigError, match=msg):
            load_config(overrides=[override])
