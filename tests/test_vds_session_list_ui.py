"""Exercise the unified session list and its drawer using the real inline JS."""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest


HTML = (Path(__file__).resolve().parents[1] / "web/index.html").read_text(encoding="utf-8")


def test_session_list_deduplicates_filters_and_keeps_drawer_tint_in_sync(tmp_path: Path) -> None:
    if not shutil.which("node"):
        pytest.skip("需要 Node 执行控制台脚本")
    sections = (
        ("async function renderVdsDetailHost()", "async function openPackDiffDrawer"),
        ("function vdsScopeZh(", "function renderVdsBreakdownHtml"),
        ("async function loadVirtualDatasetSubView(", "let _VDS_SESSION_CACHE"),
        ("function switchVdsSessionMode(", "function openVirtualTrainSampleDrawer"),
    )
    functions = []
    for start, end in sections:
        section = re.search(f"({re.escape(start)}[\\s\\S]*?)(?={re.escape(end)})", HTML)
        assert section, start
        functions.append(section[1])
    harness = r'''
const assert = require("node:assert/strict");
const nodes = new Map();
function $(key) {
  if (!nodes.has(key)) nodes.set(key, { innerHTML: "", value: "", scrollTop: 0, classList: {contains: () => true} });
  return nodes.get(key);
}
const $$ = () => [];
const esc = String, fmt = String;
const short = (s, n) => s.slice(0, n);
const jsArg = s => `'${s}'`;
const stamp = v => v || "";
const emptyRow = (_colspan, message) => message;
const VDS_DRIFT_ZH = { exact: ["快照一致", "t-done"] };
const STATE = { tab: "overview", vds: {
  graph: {nodes: [{id: "pack"}]}, selectedId: "pack", subTab: "sessions",
  sessionFilter: {project: "", q: "", usage: ""},
}};
let DRAWER_REQUEST_SEQ = 0, GOLD_ACTIVE_SID = "", _VDS_SESSION_CACHE, _VDS_SESSION_MODE;
const RAW_DRAWER = {};
const setDrawerFoot = () => {};
function renderDrawerFoot(kind) { RAW_DRAWER.kind = kind; }
function openDrawer() { DRAWER_REQUEST_SEQ++; }
function resetVdsDpoView() {}
function vdsDpoScope() { return "本包"; }
function toast(message, kind) { if (kind === "err") throw Error(message); }
function renderMessages(messages) { return messages.map(m => m.text).join("|"); }
async function loadOverview() { await renderVdsDetailHost(); }
const live = (flags = {}) => ({in_workspace: true, ...flags});
const gold = (id, usage) => ({session_id: id, project_group: "game::a", dominant_model: "model", gold_steps: 3,
  sft_windows: 4, dpo_count: 2, split: "train", snapshot_status: "exact", workspace_usage: usage});
const byId = {
  a: gold("a", live()), b: gold("b", live({sft_excluded: true})),
  c: gold("c", live({dpo_excluded: true})),
  f: {...gold("f", live({in_workspace: false})), sft_excluded: true, dpo_excluded: true},
};
const rawOnly = {session_id: "z", project_group: "game::b", assistant_steps: 5, cwd: "only-raw-folder",
  workspace_usage: live({session_excluded: true, session_exclusion_scope: "project"})};
const calls = [];
async function api(path, options) {
  calls.push([path, options]);
  if (path.endsWith("/gold")) return {readonly: true, sessions: Object.values(byId)};
  if (path.endsWith("/raw")) return {sessions: [...Object.values(byId), rawOnly]};
  if (path === "/api/dataset/draft/scopes") {
    const [update] = JSON.parse(options.body).updates;
    assert.equal(options.method, "PUT");
    assert.match(update.scope, /^session_(sft|dpo)$/);
    assert.ok(update.reason);
    byId[update.id].workspace_usage[`${update.scope.slice(8)}_excluded`] = update.action === "exclude";
    return {};
  }
  const id = path.split("/").at(-1);
  const session = byId[id] || rawOnly;
  return {...session, dataset_id: "pack", gold_messages: byId[id] ? [{role:"assistant", text:"gold text"}] : [],
    raw_messages: [{role:"assistant", text:"raw text"}]};
}
'''
    driver = r'''
const order = () => [...$("#vdsSessionRows").innerHTML.matchAll(/class="vds-session-link" title="([^"]+)"/g)].map(m => m[1]);
const drawer = () => $("#drawerBody").innerHTML;
(async () => {
  await renderVdsDetailHost();
  assert.match($("#vdsDetailHost").innerHTML, /3\. 会话/);
  assert.doesNotMatch($("#vdsDetailHost").innerHTML, /switchVdsSubTab\('(gold|raw)'\)/);
  for (const kind of ["SFT", "DPO"]) {
    assert.ok($("#vdsSubBody").innerHTML.includes(`${kind}<span class="vds-usage-caption">冻结数量</span>`));
  }
  // Counts cover distinct sessions in this dataset, not the sum of the gold and raw lists.
  assert.match($("#vdsSubBody").innerHTML, /所有项目（2 个项目 · 5 条会话）/);
  assert.match($("#vdsSubBody").innerHTML, /game::a（4 条）<\/option>/);
  assert.match($("#vdsSubBody").innerHTML, /game::b（1 条）<\/option>/);
  assert.deepEqual(order(), ["z", "b", "c", "a", "f"]);
  assert.match($("#vdsSessionRows").innerHTML, /vds-session-row vds-usage-off[^\n]*'z', 'raw'/);
  assert.match($("#vdsSessionRows").innerHTML, /vds-session-row vds-usage-sft-off[^\n]*'b', 'gold'/);
  assert.match($("#vdsSessionRows").innerHTML, /vds-session-row vds-usage-dpo-off[^\n]*'c', 'gold'/);
  assert.match($("#vdsSessionRows").innerHTML, /class="clickable vds-session-row"[^\n]*'f', 'gold'/);
  const filter = $("#vdsSessionUsage");
  filter.value = "dpo";
  filter.onchange();
  assert.deepEqual(order(), ["z", "c"]);
  filter.value = "sft";
  filter.onchange();
  assert.deepEqual(order(), ["z", "b"]);
  filter.value = "any";
  filter.onchange();
  assert.deepEqual(order(), ["z", "b", "c"]);
  $("#vdsSessionQ").value = "ONLY-RAW-FOLDER";
  $("#vdsSessionQ").oninput();
  assert.deepEqual(order(), ["z"]);
  assert.match($("#vdsSubBody").innerHTML, /game::a（4 条）<\/option>/);
  assert.match($("#vdsSessionCount").textContent, /显示 1 \/ 5 条/);
  $("#vdsSessionQ").value = "";
  filter.value = "";
  filter.onchange();
  assert.equal(calls.length, 2, "filtering does not re-fetch snapshots");

  await toggleVdsSessionUsage("pack", "a", "dpo", false);
  assert.equal(DRAWER_REQUEST_SEQ, 0, "toggling a row does not open its drawer");
  assert.deepEqual(order(), ["z", "b", "a", "c", "f"]);
  await toggleVdsSessionUsage("pack", "a", "dpo", true);
  assert.deepEqual(order(), ["z", "b", "c", "a", "f"]);
  await openDatasetSessionDrawer("pack", "z");
  assert.match(drawer(), /vds-session-detail vds-usage-off/);
  assert.equal(_VDS_SESSION_MODE, "raw");
  assert.equal(RAW_DRAWER.kind, "raw");
  await openDatasetSessionDrawer("pack", "b");
  assert.match(drawer(), /vds-session-detail vds-usage-sft-off/);
  assert.match(drawer(), /恢复 SFT/);
  assert.match($("#vdsDrawerLineageBody").innerHTML, /gold text/);
  switchVdsSessionMode("raw");
  assert.match(drawer(), /vds-session-detail vds-usage-sft-off/);
  assert.equal($("#vdsDrawerLineageBody").innerHTML, "raw text");

  $("#drawerBody").scrollTop = 250;
  await toggleVdsSessionUsage("pack", "b", "dpo", false);
  assert.match(drawer(), /vds-session-detail vds-usage-off/);
  assert.match(drawer(), /恢复 SFT/);
  assert.match(drawer(), /恢复 DPO/);
  await toggleVdsSessionUsage("pack", "b", "sft", true);
  assert.equal(_VDS_SESSION_MODE, "raw");
  assert.equal($("#drawerBody").scrollTop, 250);
  assert.match(drawer(), /vds-session-detail vds-usage-dpo-off/);
  assert.match(drawer(), /停用 SFT/);
  assert.match(drawer(), /恢复 DPO/);
  assert.deepEqual(order(), ["z", "b", "c", "a", "f"]);
  await toggleVdsSessionUsage("pack", "b", "dpo", true);
  assert.match(drawer(), /class="vds-session-detail"/);
  assert.deepEqual(order(), ["z", "c", "a", "b", "f"]);
  const updates = calls.filter(([path]) => path === "/api/dataset/draft/scopes")
    .map(([, options]) => JSON.parse(options.body).updates.map(({scope, id, action}) => [scope, id, action]));
  assert.deepEqual(updates, [
    [["session_dpo", "a", "exclude"]], [["session_dpo", "a", "auto"]],
    [["session_dpo", "b", "exclude"]], [["session_sft", "b", "auto"]], [["session_dpo", "b", "auto"]],
  ]);
})().catch(e => { console.error(e); process.exit(1); });
'''
    script = tmp_path / "session-list.cjs"
    script.write_text("\n".join((harness, *functions, driver)), encoding="utf-8")
    result = subprocess.run(["node", str(script)], capture_output=True, text=True, encoding="utf-8", timeout=10)
    assert result.returncode == 0, result.stderr
