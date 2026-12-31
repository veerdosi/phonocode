"""Paired intervals from the original evaluator for completed short screens."""
import json
import re

from eval.bootstrap import paired_bootstrap_delta
from experiments.m1.worker import ROOT

METRICS = ("whisper_en_wer","ctc_ipa_per","m1_diphthong_rate","m1_us_flap_rate",
           "speaker_cosine_sim","duration_sec","npvi","monophthong_steadiness",
           "retroflex_proxy_score","aspiration_proxy_score")


def main(backend, payload, out):
    def read(folder):
        return {r["id"]:r for r in map(json.loads,(folder/"per_utterance.jsonl").read_text().splitlines())}
    base = read(ROOT/"runs"/"stage0_base")
    records = []
    for name in payload["screens"]:
        if not re.fullmatch("m1_[a-z0-9_]+",name):
            raise ValueError(name)
        folder = ROOT/"runs"/name
        test = read(folder)
        rand = read(folder.with_name(name+"_random"))
        assert set(test) == set(rand)
        for milestone in ("M1","R0"):
            ids = [k for k in test if k.startswith(milestone+"_")]
            if not ids:
                continue
            for metric in METRICS:
                cur = {}
                for reference,rows in (("stage0",base),("control",rand)):
                    delta = paired_bootstrap_delta({k:test[k][metric] for k in ids},
                                                   {k:rows[k][metric] for k in ids})
                    cur.update({reference+"_"+key:delta[key] for key in ("delta_mean","ci_low","ci_high","n_paired")})
                records.append(dict(run=name,group=milestone,metric=metric,**cur))
    (out/"intervals.json").write_text(json.dumps(records))
    return {"statistics":len(records)}
