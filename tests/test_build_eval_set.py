"""Guards on the eval drafting plan (eval/ holds scripts, so the module is loaded by path)."""

import importlib.util
import sys

from memo_rag_lab.config import REPO_ROOT


def _module():
    spec = importlib.util.spec_from_file_location(
        "build_eval_set", REPO_ROOT / "eval" / "build_eval_set.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


def test_fresh_filing_only_reaches_fresh_jobs():
    jobs = _module().build_jobs()
    for job in jobs:
        has_fresh = any(d.split == "fresh" for d in job.docs)
        assert has_fresh == (job.category == "fresh"), job.name


def test_plan_covers_every_base_doc_and_overdrafts_each_category():
    mod = _module()
    jobs = mod.build_jobs()
    single = {d.doc_id for j in jobs if j.category == "single_hop" for d in j.docs}
    assert len(single) == 8
    for cat, need in mod.NEEDED.items():
        assert sum(j.n for j in jobs if j.category == cat) >= need * 1.5, cat
