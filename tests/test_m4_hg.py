"""M4-specific checks. These need no speech data or pretrained model."""
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from edits.m4_homographs import apply_m4_hg as cli
from experiments.m4_hg.comparison import compare, pair_scores
from experiments.m4_hg.contexts import DEV, rows, subset
from experiments.m4_hg.freeze import decimal


def test_contexts_do_not_replace_or_overlap_dev(tmp_path):
    original = DEV.read_bytes()
    assert subset(tmp_path,"full") == DEV
    texts = {json.loads(r)["text"] for r in original.splitlines()}
    for group, count in [("screen",4),("unseen",12)]:
        cases = {r["id"]:r for r in rows(group)}
        assert len(cases)==count
        assert list(map(json.loads,subset(tmp_path,group).read_text().splitlines())) == list(cases.values())
        for k,r in cases.items():
            assert r["text"] not in texts
            texts.add(r["text"])
            h = r["homograph_pair"]
            assert h["surface_form"]=="main" and "main" in r["text"].split()
            mate = cases[h["partner_id"]]
            assert mate["homograph_pair"]["partner_id"] == k
            assert mate["homograph_pair"]["sense_lang"] != h["sense_lang"]
            if k[:2] in {"U1","U2","U3","S2"}:
                assert r["text"].split("main")[0] == mate["text"].split("main")[0]
    assert DEV.read_bytes()==original


def test_pair_resampling_respects_reciprocal_pairs():
    def sample(flags):
        records = list(rows("screen"))
        return {r["id"]:dict(r, homograph_result=dict(r["homograph_pair"],homograph_correct=bool(f)),
                             m4_homograph_acc=int(f)) for r,f in zip(records,flags,strict=True)}
    a,b = sample((1,1,1,0)),sample((1,0,1,0))
    assert pair_scores(a,"strict")=={"S1":1,"S2":0}
    ci = compare(a,dict(reversed(list(b.items()))))
    assert ci["by_pair"]["strict"]["delta_mean"]==.5
    assert ci["by_pair"]["strict"]["n_paired"]==2
    assert ci["by_pair"]["mean"]["delta_mean"]==.25
    assert ci["paired_prompts"]["m4_homograph_acc"]["n_paired"]==4
    del a["S2H"]
    with pytest.raises(ValueError):
        pair_scores(a,"strict")
    with pytest.raises(ValueError):
        compare(a,b)
    other = sample((1,0,1,0))
    other["S1H"]["homograph_result"]["sense_lang"] = "en"
    with pytest.raises(ValueError,match="Duplicate"):
        pair_scores(other,"strict")
    with pytest.raises(ValueError,match="Unmatched"):
        compare(b,other)


def test_context_readout_fixes_speech_inputs_and_rejects_different_prefix():
    from experiments.m4_hg.routing import context_test

    class Reader:
        def __init__(self):
            self.speech = []

        def tfmr(self, inputs_embeds, use_cache):
            from types import SimpleNamespace
            assert not use_cache
            self.speech.append(inputs_embeds[:, 3:].clone())
            return SimpleNamespace(last_hidden_state=inputs_embeds.cumsum(1))

        def speech_head(self, x):
            logits = x.new_zeros((*x.shape[:2], 6561))
            logits[..., 9] = x[..., 0]
            # A competing alternate should not count as a native row.
            logits[..., 4] = 50
            return logits

    t3 = Reader()
    cache = {}
    for i,uid in enumerate(["PE","PH"]):
        x = torch.zeros(2,12,1)
        x[:,2] = 2*i
        x[:,3:] = i+1
        cache[uid] = (x,3,[26,137,10+i])
    base = {uid:{"phones":[[2,"m"]]} for uid in cache}
    result = context_test(t3,["P"],base,cache,[4,9])
    assert torch.equal(t3.speech[0],t3.speech[1])
    assert torch.equal(t3.speech[2],t3.speech[3])
    assert not torch.equal(t3.speech[0],t3.speech[2])
    for item in result.values():
        assert item["frames"] == [1,2,3,4,5]
        assert all(h-e == 2 for e,h in zip(item["PE"],item["PH"],strict=True))
    cache["PH"][2].insert(0,5)
    with pytest.raises(ValueError, match="Different text prefixes"):
        context_test(t3,["P"],base,cache,[4,9])


def test_exported_edit_and_model_pin():
    assert cli.PIN==json.loads(Path("config/model_pin.json").read_text())["sha256"]
    for name in ("tokenizer.json","ve.safetensors","conds.pt"):
        assert name not in cli.SLICES
        assert cli.PIN[name]==cli.RESULT[name]
    count = 0
    for specs in cli.SLICES.values():
        for axis,ids,data in specs.values():
            assert axis in (0,1)
            assert len(ids)==len(set(ids))
            numbers = data.split()
            assert len(numbers) in (len(ids)*1024,len(ids)*512)
            count += len(numbers)
            for num in numbers:
                assert decimal(float(num))==num
    assert count == cli.CHANGED == 21504


def test_standalone_row_column_orientation_and_wrong_base(tmp_path,monkeypatch):
    name = "t3_cfg.safetensors"
    base,target = tmp_path/"base",tmp_path/"edited"
    base.mkdir()
    initial = {"rows":torch.zeros((2,3)), "cols":torch.zeros((3,2))}
    save_file(initial,str(base/name))
    reference = {"rows":torch.tensor([[0.,0.,0.],[1.,2.,3.]]),
                 "cols":torch.tensor([[4.,0.],[5.,0.],[6.,0.]])}
    save_file(reference,str(tmp_path/name))
    monkeypatch.setattr(cli,"PIN",{name:cli.sha256(base/name)})
    monkeypatch.setattr(cli,"RESULT",{name:cli.sha256(tmp_path/name)})
    monkeypatch.setattr(cli,"SLICES",{name:{"rows":(0,[1],"1 2 3"),"cols":(1,[0],"4 5 6")}})
    monkeypatch.setattr(cli,"CHANGED",6)
    assert cli.apply(base,target)==6
    assert (target/name).read_bytes()==(tmp_path/name).read_bytes()
    with pytest.raises(FileExistsError):
        cli.apply(base,target)
    with pytest.raises(ValueError):
        cli.apply(base,base)
    (base/name).write_bytes(b"unexpected")
    with pytest.raises(ValueError,match="digest"):
        cli.apply(base,tmp_path/"unbuilt")
    assert not (tmp_path/"unbuilt").exists()
