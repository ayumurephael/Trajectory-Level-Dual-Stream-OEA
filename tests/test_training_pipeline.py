"""Standalone release-format round trip, from indexed tar members to resumed inference."""
import hashlib
import io
import json
import shutil
import sys
import tarfile

import numpy as np
import pytest
import torch

from shifted_attention import train as trainer
from shifted_attention.data import PROFILE, Corpus, build_index, validation_halves
from shifted_attention.evaluation.inference import Predictor
from shifted_attention.lineage import audit_lineage


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_member(archive, name, fields):
    payload = io.BytesIO()
    np.savez(payload, **fields)
    entry = tarfile.TarInfo(name)
    entry.size = payload.tell()
    payload.seek(0)
    archive.addfile(entry, payload)


def make_release(root):
    # Each half of validation has a healthy and a rankable fault window.
    for role,low,high in (("train",0,80), ("validation",80,90), ("test",90,100)):
        folder = root/role
        (folder/"shards").mkdir(parents=True)
        ancestors = []
        ident = 0
        while len(ancestors) < 2:
            key = f"{PROFILE}|generic|4|linear|{ident}".encode()
            if low <= int(digest(key),16) % 100 < high:
                ancestors.append(ident)
            ident += 1
        manifest = []
        shard = "shards/fixture.tar"
        with tarfile.open(folder/shard, "w") as archive:
            for ancestor in ancestors:
                for episode in (0,1):
                    window = digest(f"{role}/{ancestor}/{episode}".encode())[:32]
                    rng = np.random.default_rng(ancestor*2 + episode)
                    t, n = 11 + episode, 4
                    values = rng.standard_normal((t,n)).astype("f4")
                    observed = np.ones((t,n), dtype=bool)
                    observed[1:3,2] = False
                    values[~observed] = np.nan
                    anomaly = np.full(t,False)
                    roots = np.full(n,False)
                    if episode:
                        roots[1] = True
                        anomaly[5:9] = True
                        values[anomaly,1] += 2
                    write_member(archive, f"{window}.input.npz", {
                        "values":values, "observed":observed, "time":np.arange(t,dtype="f8"),
                        "channel_valid":np.ones(n,dtype=bool)})
                    write_member(archive, f"{window}.target.npz", {
                        "R":roots, "R_known":np.ones(n,dtype=bool), "E":np.ones(n,dtype=bool),
                        "Y":anomaly, "Y_known":np.ones(t,dtype=bool)})
                    manifest.append(dict(id=window, N=n, K=episode, mode="process" if episode else "healthy",
                                         family="linear", ancestor=ancestor, focal=None, shard=shard))
        with tarfile.open(folder/shard,"r") as archive:
            for row in manifest:
                for kind in ("input", "target"):
                    entry = archive.getmember(f"{row['id']}.{kind}.npz")
                    row[f"{kind}_offset"], row[f"{kind}_size"] = entry.offset_data, entry.size
        raw = "".join(json.dumps(row)+"\n" for row in manifest).encode()
        (folder/"manifest.jsonl").write_bytes(raw)
        common = dict(profile=PROFILE, smoke=True, windows=len(manifest), manifest_sha256=digest(raw))
        audit = json.dumps(dict(split=role, **common)).encode()
        (folder/"audit.json").write_bytes(audit)
        (folder/"_SUCCESS").write_text(json.dumps(dict(audit_sha256=digest(audit),**common)),encoding="utf8")
        build_index(folder)


@pytest.fixture()
def release(tmp_path_factory):
    # Release filenames include a SHA-256; use a short pytest temp directory
    # to stay within ordinary Windows filesystem path limits.
    root = tmp_path_factory.mktemp("oa")
    make_release(root)
    return root


def test_lineage_audit_and_rejected_misassignments(release):
    train,val,test = (Corpus(release/name) for name in ("train","validation","test"))
    select,cal = validation_halves(val.table, tiny=True)
    result = audit_lineage(train,val,test,select,cal,fixture=True)
    assert result["total_unique_window_ids"] == 12
    assert len(result["pairwise_intersections"]) == 6
    assert set(result["pairwise_intersections"].values()) == {0}
    assert {k:v["ancestors"] for k,v in result["partitions"].items()} == {
        "train":2, "selection":1, "calibration":1, "test":2}
    with pytest.raises(ValueError,match="partition validation"):
        audit_lineage(train,val,test,select,select,fixture=True)
    with pytest.raises(ValueError,match="overlapping ancestral"):
        audit_lineage(train,val,test,np.array([0,2]),np.array([1,3]),fixture=True)
    with pytest.raises(ValueError,match="frozen selection"):
        audit_lineage(train,val,test,cal,select,fixture=True)
    test.table=test.table.copy()
    test.table[0]["id"]=train.table[0]["id"]
    with pytest.raises(ValueError,match="duplicate window"):
        audit_lineage(train,val,test,select,cal,fixture=True)
    test.table[0]["ancestor"]=train.table[0]["ancestor"]
    with pytest.raises(ValueError,match="wrong hash bucket"):
        audit_lineage(train,val,test,select,cal,fixture=True)


def test_training_validation_resume_and_inference(release, tmp_path, monkeypatch):
    torch_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        def run(output, resume=False):
            argv = ["train", "--dataset",str(release),"--output",str(output),"--fixture","--device","cpu",
                    "--workers","0","--steps","2","--interval","1","--warmup","1","--global-batch","2",
                    "--microbatch","1","--eval-batch","2","--patch-width","4"]
            monkeypatch.setattr(sys, "argv", argv + (["--resume"] if resume else []))
            trainer.main()

        full = tmp_path/"full"
        run(full)
        record = json.loads((full/"complete.json").read_text(encoding="utf8"))
        assert record["step"] == 2 and record["consumed"] == 4
        assert record["best_step"] in (1,2)
        assert all(np.isfinite(record[key]) for key in ("threshold","root_map","point_ap"))
        for file in ("selection-000001.json","selection-000002.json","calibration.json","synthetic-test.json"):
            assert (full/file).is_file()
        # Recreate exactly the state published after step 1, then train step 2 again.
        resumed = tmp_path/"resumed"
        resumed.mkdir()
        for name in ("best.pt","latest.pt","step-000001.pt"):
            shutil.copyfile(full/"step-000001.pt",resumed/name)
        run(resumed,resume=True)
        repeated = json.loads((resumed/"complete.json").read_text(encoding="utf8"))
        assert repeated == record
        a,b = [torch.load(path/"latest.pt",map_location="cpu",weights_only=False) for path in (full,resumed)]
        assert a["model_config"]["unique_blocks"] == 8 and a["model_config"]["loops"] == 1
        assert a["model_config"]["architecture_id"] == "trajectory-level-dual-stream-oea-8x1-v1"
        for name, value in a["model"].items():
            torch.testing.assert_close(value,b["model"][name],rtol=0,atol=0)
        for i, state in a["optimizer"]["state"].items():
            for name,value in state.items():
                torch.testing.assert_close(value,b["optimizer"]["state"][i][name],rtol=0,atol=0)
        np.testing.assert_array_equal(a["consumed_indices"],b["consumed_indices"])
        rng = np.random.default_rng(170)
        series = rng.normal(size=(17,4)).astype("f4")
        clock = np.arange(len(series),dtype="f8")
        series[7] = np.nan
        reference = series[:6].copy()
        predictor = Predictor(full/"best.pt","cpu")
        twin = Predictor(resumed/"best.pt","cpu")
        # Exercise the public inference loader and training-resume guard with a
        # checkpoint carrying an incompatible recurrent topology, before loading weights.
        foreign = dict(a["model_config"], architecture_id="looped-trajectory-level-oea-4x2-v1",
                       unique_blocks=4, loops=2)
        incompatible = {"model_config": foreign, "contract": a["contract"], "model": {}}
        foreign_path = tmp_path / "foreign.pt"
        torch.save(incompatible, foreign_path)
        with pytest.raises(ValueError, match="checkpoint architecture"):
            Predictor(foreign_path, "cpu")
        with pytest.raises(ValueError, match="checkpoint architecture"):
            trainer.check_checkpoint_contract(incompatible, a["contract"])
        for engine in (predictor, twin):
            scores, hits = engine.anomaly(series,clock,ref=reference,width=8,stride=4)
            assert np.isfinite(scores).all() and hits[7]==0 and scores[7]==0
            assert np.all(np.delete(hits,7)>0)
        r1,valid,windows = predictor.root(series,clock,2,17,ref=reference)
        r2,*_ = twin.root(series,clock,2,17,ref=reference)
        np.testing.assert_array_equal(r1,r2)
        assert valid.all() and windows==1 and np.all((r1>0)&(r1<1))
    finally:
        torch.set_num_threads(torch_threads)
