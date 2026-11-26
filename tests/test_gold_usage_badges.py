"""Session list and drawer distinguish frozen counts from independent workspace controls."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

HTML = (Path(__file__).resolve().parents[1] / "web/index.html").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def renderer(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if not shutil.which("node"):
        pytest.skip("需要 Node 执行控制台脚本")
    functions = re.search(r"(function vdsScopeZh\(scope\) \{[\s\S]*?)\nfunction mergeVdsSessions", HTML)
    assert functions is not None
    js = tmp_path_factory.mktemp("kind-controls") / "controls.cjs"
    js.write_text(r'''
const esc = v => String(v == null ? "" : v).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const fmt = String, jsArg = v => `'${v}'`;
''' + functions[1] + r'''
const { row, dataset } = JSON.parse(process.argv[2]);
const usage = vdsWorkspaceUsage(row, {workspaceRow: dataset === "workspace"});
const cells = ["sft", "dpo"].map((kind, i) => renderVdsSessionUsageCell(dataset, row.session_id, usage, kind, i === 0 ? row.sft_windows : row.dpo_count));
console.log(JSON.stringify({cells, drawer: renderVdsSessionUsageControlsHtml(dataset, row)}));
''', encoding="utf-8")
    return js


def render(renderer: Path, row: dict, dataset: str = "frozen") -> dict:
    result = subprocess.run(
        ["node", str(renderer), json.dumps({"row": {"session_id": "s1", **row}, "dataset": dataset})],
        capture_output=True, text=True, encoding="utf-8", timeout=10, check=True,
    )
    return json.loads(result.stdout)


def buttons(html: str) -> dict[str, str]:
    return {m[1]: m[0] for m in re.finditer(r'<button\b[^>]*data-vds-kind="([^"]+)"[^>]*>.*?</button>', html)}


def visible_text(html: str) -> str:
    return re.sub(r"<[^>]+>", "", html).strip()


@pytest.mark.parametrize(("sft_off", "dpo_off"), [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize(("sft_count", "dpo_count"), [(4, 2), (0, 15), (0, 0)])
def test_frozen_counts_are_unmodified_and_each_channel_has_its_own_control(
    renderer: Path, sft_off: bool, dpo_off: bool, sft_count: int, dpo_count: int,
) -> None:
    result = render(renderer, {
        "sft_windows": sft_count, "dpo_count": dpo_count,
        "workspace_usage": {"in_workspace": True, "sft_excluded": sft_off, "dpo_excluded": dpo_off},
    })
    assert set(buttons(result["drawer"])) == {"sft", "dpo"}
    for kind, count, off, cell in zip(("sft", "dpo"), (sft_count, dpo_count), (sft_off, dpo_off), result["cells"]):
        assert "仅DPO" not in cell
        compact = buttons(cell)
        assert set(compact) == {kind}
        mark = "停" if off else ""
        action = "恢复" if off else "停用"
        assert visible_text(compact[kind]) == f"{count}{mark}"
        assert "event.stopPropagation();" in compact[kind]
        assert f"'{kind}', {str(off).lower()}" in compact[kind]
        drawer_button = buttons(result["drawer"])[kind]
        assert visible_text(drawer_button) == f"{kind.upper()}{mark}"
        assert (f"vds-usage-{kind}-off" in drawer_button) is off
        assert "不改变另一项或历史包" in drawer_button
        assert f'aria-label="{action} {kind.upper()}' in drawer_button


@pytest.mark.parametrize(("scope", "label"), [("project", "项目级"), ("session", "会话级")])
def test_inherited_exclusion_locks_both_workflow_controls(renderer: Path, scope: str, label: str) -> None:
    result = render(renderer, {
        "sft_windows": 4, "dpo_count": 2,
        "workspace_usage": {"in_workspace": True, "session_excluded": True, "session_exclusion_scope": scope},
    })
    for kind, cell in zip(("SFT", "DPO"), result["cells"]):
        assert "<button" not in cell
        assert "停" in visible_text(cell)
        assert f"已由{label}停用" in cell
        assert f"{kind}，" in cell
    assert "<button" not in result["drawer"]
    assert visible_text(result["drawer"]) == "工作区训练SFT停DPO停"


@pytest.mark.parametrize("workspace_usage", [None, {"in_workspace": False, "sft_excluded": True, "dpo_excluded": True}])
def test_missing_or_deleted_workspace_does_not_make_frozen_state_editable(renderer: Path, workspace_usage: dict | None) -> None:
    result = render(renderer, {
        "sft_windows": 0, "dpo_count": 15, "sft_excluded": True, "dpo_excluded": True,
        "workspace_usage": workspace_usage,
    })
    assert [visible_text(cell) for cell in result["cells"]] == ["0", "15"]
    assert all("<button" not in cell and "is-off" not in cell for cell in result["cells"])
    assert result["drawer"] == ""


def test_workspace_fallback_counts_and_controls(renderer: Path) -> None:
    result = render(renderer, {"sft_windows": 0, "dpo_count": 15, "sft_excluded": True}, "workspace")
    assert visible_text(buttons(result["cells"][0])["sft"]) == "0停"
    assert visible_text(buttons(result["cells"][1])["dpo"]) == "15"


def test_inline_script_syntax_ok(tmp_path: Path) -> None:
    if not shutil.which("node"):
        pytest.skip("需要 node 检查内联脚本")
    script = "\n".join(re.findall(r"<script(?:\s[^>]*)?>([\s\S]*?)</script>", HTML))
    path = tmp_path / "index.inline.js"
    path.write_text(script, encoding="utf-8")
    result = subprocess.run(["node", "--check", str(path)], capture_output=True, text=True, encoding="utf-8", timeout=10)
    assert result.returncode == 0, result.stderr
