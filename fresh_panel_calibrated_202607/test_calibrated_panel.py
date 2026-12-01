"""Synthetic finalized-state, vault, tamper, numeric, and protocol tests."""
from __future__ import annotations
import copy, json, shutil, sys, tempfile, unittest
import numpy as np
import torch
from pathlib import Path
PANEL=Path(__file__).parent; sys.path.insert(0,str(PANEL))
from common import (calibration_eligible,canonical_json,core_spec_hash,load_json,panel_cardinalities,preregistration_body_hash,promote_bundle,require_finalized_preregistration,
                    sha256_file,sha256_tree,source_bundle_hash,write_json_atomic)
from confirmation import release_confirmation,verify_confirmation_plan
from analyze_panel import (cell_metrics,macro,outcome,require_canonical_forecast_actual_ids,
                           validate_actual_inventory)
from evaluate_after_stage_b import started_marker
from calibration_validation import recompute_calibration,verify_calibration_lock
from parent_artifacts import complete_parent,parent_checkpoint_hash
from scoring import auc_lower,tpr_at_one_percent
from forecast_stage_b import confirmation_id_map
from seal_stage_b import _payload_scores,_validate_forecast_vectors
from training_text import training_bytes

class CalibratedPanelTests(unittest.TestCase):
    def setUp(self)->None:
        self.temp=tempfile.TemporaryDirectory(); base=Path(self.temp.name); self.panel=base/"fresh_panel_calibrated_202607"; shutil.copytree(PANEL,self.panel,ignore=shutil.ignore_patterns("__pycache__")); self.oral=base/"oral_swing"; self.oral.mkdir(); self.root=base/"run"; self.vault=base/"external_confirmation_vault"; self._finalize_spec(); self._state()
    def tearDown(self)->None: self.temp.cleanup()
    def _finalize_spec(self)->None:
        spec=json.loads((self.panel/"panel_spec.json").read_text()); reg=spec["preregistration"]; reg.update({"status":"finalized","sha256":"0"*64}); write_json_atomic(self.panel/"panel_spec.json",spec)
        prereg=self.oral/"PREREGISTER_forecast_calibrated.md"; prereg.write_text(f"synthetic finalized preregistration\nFINALIZATION_RECORD_SHA256: {'0'*64}\n")
        final=self.oral/"FINALIZATION_forecast_calibrated.json"; write_json_atomic(final,{"schema_version":1,"stage":"finalization-anchors","core_spec_sha256":core_spec_hash(spec),"source_bundle_sha256":source_bundle_hash(self.panel),"preregistration_body_sha256":preregistration_body_hash(prereg.read_text()),"prior_inventory_entry_count":191,"earlier_powered_inventory_sha256":"1"*64,"powered_stage_a_lock_sha256":"2"*64})
        prereg.write_text(f"synthetic finalized preregistration\nFINALIZATION_RECORD_SHA256: {sha256_file(final)}\n")
        checksum=sha256_file(prereg); (self.oral/"PREREGISTER_forecast_calibrated.sha256").write_text(checksum+"  PREREGISTER_forecast_calibrated.md\n"); reg["sha256"]=checksum; write_json_atomic(self.panel/"panel_spec.json",spec)
    def _state(self)->None:
        spec=load_json(self.panel/"panel_spec.json"); counts=panel_cardinalities(spec); self.root.mkdir(); manifests=self.root/"manifests"; manifests.mkdir(); inventory=self.root/"prior_inventory.json"; write_json_atomic(inventory,{"synthetic":True})
        bundle=self.vault/"fresh_calibrated_confirmation_v1"; bundle.mkdir(parents=True); pairs=[]
        for block in [row for row in spec["panel"]["blocks"] if row["cohort"]=="confirmation"]:
            name=f"{block['pair_id']}.json"; rows=[{"set":"A","text":"a words"},{"set":"B","text":"b words"},{"set":"holdout","text":"h words"}]; write_json_atomic(bundle/name,rows); pairs.append({**block,"manifest_file":name,"manifest_sha256":sha256_file(bundle/name)})
        write_json_atomic(bundle/"manifest_index.json",{"schema_version":2,"study_id":spec["study_id"],"cohort":"confirmation","pairs":pairs})
        commitment={"schema_version":2,"cohort":"confirmation","block_count":12,"manifest_index_sha256":sha256_file(bundle/"manifest_index.json"),"vault_bundle_tree_sha256":sha256_tree(bundle),"metadata_commitment":"synthetic"}; write_json_atomic(manifests/"confirmation_commitment.json",commitment)
        cal_pairs=[]; cells=[]
        for block in [row for row in spec["panel"]["blocks"] if row["cohort"]=="calibration"]:
            rows=[{"set":role,"partition":"screen","gid":f"{block['pair_id']}_{role}_screen_{number:03d}","text":f"{role} training {number}"} for role in ("A","B","holdout") for number in range(100)]
            manifest=manifests/"calibration"/f"{block['pair_id']}.json"; write_json_atomic(manifest,rows); pair={**block,"manifest":str(manifest),"manifest_sha256":sha256_file(manifest),"dose_cells":[]}
            for dose in spec["panel"]["candidate_doses"]:
                cell={**dose,"cell_id":f"{block['pair_id']}_p{dose['effective_passes']}"}
                for role in ("A","B"):
                    train=manifests/"calibration"/"training"/f"{cell['cell_id']}_train_{role}.txt"; train.parent.mkdir(parents=True,exist_ok=True); train.write_bytes(training_bytes(rows,block,dose,role)); cell[f"train_{role}"]=str(train); cell[f"train_{role}_sha256"]=sha256_file(train); cell[f"parent_{role}"]=str(self.root/"parents"/"calibration"/block["pair_id"]/f"p{dose['effective_passes']}"/f"parent_{role}")
                pair["dose_cells"].append(cell); cells.append(cell)
            cal_pairs.append(pair)
        cal_index=manifests/"calibration"/"manifest_index.json"; write_json_atomic(cal_index,{"schema_version":2,"cohort":"calibration","pairs":cal_pairs,"dose_cells":cells})
        prereg_record=require_finalized_preregistration(self.panel,spec)
        source={item.name:sha256_file(item) for item in self.panel.iterdir() if item.is_file() and item.suffix in {".py",".sh",".sh",".md",".json"}}
        stage={"schema_version":1,"stage":"A-calibration-visible","panel_spec_sha256":sha256_file(self.panel/"panel_spec.json"),"cardinalities":counts,"preregistration":prereg_record,"prior_inventory":{"path":str(inventory),"sha256":sha256_file(inventory),"entry_count":191},"confirmation_commitment":{"path":str(manifests/"confirmation_commitment.json"),"sha256":sha256_file(manifests/"confirmation_commitment.json"),"manifest_index_sha256":commitment["manifest_index_sha256"],"block_count":12},"artifact_hashes":{},"source_hashes":source,"calibration_manifest_index":str(cal_index),"confirmation_inaccessible_to_calibration_beyond_hash_commitment":True}; write_json_atomic(self.root/"stage_a_lock.json",stage)
        stage_sha=sha256_file(self.root/"stage_a_lock.json")
        for pair in cal_pairs:
            rows=load_json(pair["manifest"]); ids={role:[row["gid"] for row in rows if row["set"]==role] for role in ("A","holdout")}; a={"A":[0.]*80+[2.]*20,"holdout":[1.]*100}; b={"A":[0.]*50+[2.]*50,"holdout":[1.]*100}
            for cell in pair["dose_cells"]:
                hashes={}
                for role in ("A","B"):
                    parent=Path(cell[f"parent_{role}"]); parent.mkdir(parents=True); (parent/"config.json").write_text("{}")
                    complete_parent(parent,{"cohort":"calibration","cell_id":cell["cell_id"],"pair_id":pair["pair_id"],"role":role,"training_text_sha256":cell[f"train_{role}_sha256"],"stage_a_lock_sha256":stage_sha,"calibration_lock_sha256":None}); hashes[role]=parent_checkpoint_hash(parent)
                result={"schema_version":1,"stage":"calibration-endpoint-only","cell_id":cell["cell_id"],"pair_id":pair["pair_id"],"family":pair["family"],"effective_passes":cell["effective_passes"],"epochs":cell["epochs"],"repetition":cell["repetition"],"stage_a_lock_sha256":stage_sha,"manifest_sha256":sha256_file(pair["manifest"]),"parent_checkpoint_sha256":hashes,"a_auc":auc_lower(a["A"],a["holdout"]),"b_on_a_auc":auc_lower(b["A"],b["holdout"]),"record_scores":{"ids":ids,"endpoint_nll_a":a,"endpoint_nll_b":b},"target_merges_loaded":False,"full_vocabulary_logits_deposited":False}; write_json_atomic(self.root/"calibration"/f"{cell['cell_id']}.endpoint.json",result)
        deposit,lock=recompute_calibration(self.root,self.panel); scores=self.root/"calibration"/"calibration_scores.json"; write_json_atomic(scores,deposit); lock["scores_sha256"]=sha256_file(scores); write_json_atomic(self.root/"calibration"/"calibration_lock.json",lock)
    def test_finalized_gate_binds_exact_source_and_anchor_hashes(self)->None:
        spec=load_json(self.panel/"panel_spec.json"); record=require_finalized_preregistration(self.panel,spec); self.assertEqual(record["source_bundle_sha256"],source_bundle_hash(self.panel)); self.assertEqual(record["earlier_powered_inventory_sha256"],"1"*64)
    def test_alternate_matching_preregistration_bundle_cannot_redirect_trust(self)->None:
        original=self.oral/"FINALIZATION_forecast_calibrated.json"; original_hash=sha256_file(original); alternate=self.panel.parent/"alternate_anchor"; alternate.mkdir()
        spec=load_json(self.panel/"panel_spec.json"); reg=spec["preregistration"]; reg.update({"path":"../alternate_anchor/forged.md","checksum_path":"../alternate_anchor/forged.sha256","finalization_record_path":"../alternate_anchor/forged-finalization.json","sha256":"0"*64}); write_json_atomic(self.panel/"panel_spec.json",spec)
        forged_prereg=alternate/"forged.md"; forged_prereg.write_text(f"forged but internally matching\nFINALIZATION_RECORD_SHA256: {'0'*64}\n")
        forged_final=alternate/"forged-finalization.json"; write_json_atomic(forged_final,{"schema_version":1,"stage":"finalization-anchors","core_spec_sha256":core_spec_hash(spec),"source_bundle_sha256":source_bundle_hash(self.panel),"preregistration_body_sha256":preregistration_body_hash(forged_prereg.read_text()),"prior_inventory_entry_count":191,"earlier_powered_inventory_sha256":"1"*64,"powered_stage_a_lock_sha256":"2"*64})
        forged_prereg.write_text(f"forged but internally matching\nFINALIZATION_RECORD_SHA256: {sha256_file(forged_final)}\n"); reg["sha256"]=sha256_file(forged_prereg); (alternate/"forged.sha256").write_text(reg["sha256"]+"  forged.md\n"); write_json_atomic(self.panel/"panel_spec.json",spec)
        with self.assertRaises(RuntimeError): require_finalized_preregistration(self.panel,spec)
        self.assertEqual(sha256_file(original),original_hash)
    def test_finalization_mutation_and_forged_selection_are_rejected(self)->None:
        (self.panel/"README.md").write_text((self.panel/"README.md").read_text()+"\nmutation\n")
        with self.assertRaises(RuntimeError): require_finalized_preregistration(self.panel,load_json(self.panel/"panel_spec.json"))
        self.tearDown(); self.setUp()
        lock=self.root/"calibration"/"calibration_lock.json"; value=load_json(lock); value["selected_by_family"]["olmo2_1b"]["effective_passes"]=12; write_json_atomic(lock,value)
        with self.assertRaises(RuntimeError): verify_calibration_lock(self.root,self.panel)
    def test_post_finalization_preregistration_rewrite_cannot_be_rescued_by_checksum_and_spec_sha(self)->None:
        prereg=self.oral/"PREREGISTER_forecast_calibrated.md"; prereg.write_text(prereg.read_text()+"rewritten protocol prose after finalization\n")
        digest=sha256_file(prereg); checksum=self.oral/"PREREGISTER_forecast_calibrated.sha256"; checksum.write_text(digest+"  PREREGISTER_forecast_calibrated.md\n")
        spec=load_json(self.panel/"panel_spec.json"); spec["preregistration"]["sha256"]=digest; write_json_atomic(self.panel/"panel_spec.json",spec)
        with self.assertRaises(RuntimeError): require_finalized_preregistration(self.panel,spec)
    def test_external_vault_release_is_atomic_idempotent_and_canonical(self)->None:
        first=release_confirmation(self.root,self.panel,self.vault); before=sha256_file(first); second=release_confirmation(self.root,self.panel,self.vault); self.assertEqual(first,second); self.assertEqual(before,sha256_file(second)); plan=verify_confirmation_plan(self.root,self.panel,self.vault); self.assertEqual(len(plan["cells"]),12); self.assertEqual([row["pair_id"] for row in plan["cells"]],[f"olmo2_1b_s{n}" if n in (76,79,82,85) else f"qwen3_17b_s{n}" if n in (77,80,83,86) else f"llama32_1b_s{n}" for n in range(76,88)]); self.assertFalse((self.root/"manifests"/"confirmation"/"manifest_index.json").exists())
    def test_tampered_vault_index_and_plan_are_rejected(self)->None:
        release_confirmation(self.root,self.panel,self.vault); index=self.vault/"fresh_calibrated_confirmation_v1"/"manifest_index.json"; index.chmod(0o644); value=load_json(index); value["pairs"][0]["family"]="qwen3_17b"; write_json_atomic(index,value)
        with self.assertRaises(RuntimeError): verify_confirmation_plan(self.root,self.panel,self.vault)
    def test_tampered_manifest_plan_and_stage_lock_are_rejected(self)->None:
        release_confirmation(self.root,self.panel,self.vault); manifest=self.vault/"fresh_calibrated_confirmation_v1"/"olmo2_1b_s76.json"; manifest.chmod(0o644); value=load_json(manifest); value[0]["text"]="tampered"; write_json_atomic(manifest,value)
        with self.assertRaises(RuntimeError): verify_confirmation_plan(self.root,self.panel,self.vault)
    def test_regenerated_training_rejects_coordinated_plan_tamper(self)->None:
        release_confirmation(self.root,self.panel,self.vault); release=self.vault/"released_confirmation_plan_v1"; plan_path=release/"confirmation_plan.json"; plan=load_json(plan_path); train=release/plan["cells"][0]["train_A_file"]; train.chmod(0o644); train.write_text("coordinated tamper",encoding="utf-8"); plan["cells"][0]["train_A_sha256"]=sha256_file(train); plan_path.chmod(0o644); write_json_atomic(plan_path,plan)
        record=self.root/"confirmation_release.json"; value=load_json(record); value["plan_sha256"]=sha256_file(plan_path); value["vault_release_bundle_sha256"]=sha256_tree(release); record.chmod(0o644); write_json_atomic(record,value)
        with self.assertRaises(RuntimeError): verify_confirmation_plan(self.root,self.panel,self.vault)
    def test_pre_target_retry_partial_output_and_actual_inventory_attack(self)->None:
        destination=self.root/"pre_target"/"cell"; interrupted=destination.parent/".cell.interrupted"; interrupted.mkdir(parents=True); (interrupted/"partial").write_text("partial")
        def build(path:Path)->None: write_json_atomic(path/"complete.json",{"complete":True})
        self.assertEqual(promote_bundle(destination,build),destination); self.assertEqual(promote_bundle(destination,build),destination); self.assertTrue(interrupted.exists())
        release_confirmation(self.root,self.panel,self.vault); plan=verify_confirmation_plan(self.root,self.panel,self.vault)
        for cell in plan["cells"]:
            (self.root/"actual"/"started").mkdir(parents=True,exist_ok=True); (self.root/"actual"/f"{cell['cell_id']}.actual.json").touch(); (self.root/"actual"/"started"/f"{cell['cell_id']}.started.json").touch()
        validate_actual_inventory(self.root,plan); (self.root/"actual"/"forged.actual.json").touch()
        with self.assertRaises(RuntimeError): validate_actual_inventory(self.root,plan)
    def test_decision_gate_states_are_explicit(self)->None:
        support={"olmo2_1b":3,"qwen3_17b":3,"llama32_1b":3}
        self.assertEqual(outcome(True,support,{}),"success"); self.assertEqual(outcome(False,support,{}),"falsified")
        support["olmo2_1b"]=2; self.assertEqual(outcome(True,support,{}),"underinformative")
        self.tearDown(); self.setUp()
        release_confirmation(self.root,self.panel,self.vault); plan=self.vault/"released_confirmation_plan_v1"/"confirmation_plan.json"; plan.chmod(0o644); value=load_json(plan); value["cells"][0]["effective_passes"]=12; write_json_atomic(plan,value)
        with self.assertRaises(RuntimeError): verify_confirmation_plan(self.root,self.panel,self.vault)
    def test_lock_tamper_tsv_elimination_and_started_retry_block(self)->None:
        release_confirmation(self.root,self.panel,self.vault); self.assertFalse(any(self.root.rglob("*.tsv")))
        stage=self.root/"stage_a_lock.json"; stage.chmod(0o644); value=load_json(stage); value["panel_spec_sha256"]="0"*64; write_json_atomic(stage,value)
        with self.assertRaises(RuntimeError): verify_confirmation_plan(self.root,self.panel,self.vault)
        self.tearDown(); self.setUp(); release_confirmation(self.root,self.panel,self.vault); cell=verify_confirmation_plan(self.root,self.panel,self.vault)["cells"][0]
        for role in ("A","B"):
            parent=Path(cell[f"parent_{role}"]); parent.mkdir(parents=True); (parent/"config.json").write_text("{}")
        lock=self.root/"fake.lock"; lock.write_text("{}")
        started_marker(self.root,cell,lock,self.vault)
        with self.assertRaises(FileExistsError): started_marker(self.root,cell,lock,self.vault)
    def test_seal_recomputes_canonical_payload_and_rejects_coordinated_id_substitution(self)->None:
        weights=[.1,.2,.3,.4,.5,.6,.7,.8,.9]; records=[{"gid":f"{role}-{number:03d}","set":role,"partition":"confirm"} for role in ("A","B","holdout") for number in range(250)]; expected_ids=confirmation_id_map(records)
        with tempfile.TemporaryDirectory() as temporary:
            temporary=Path(temporary); parent_a,parent_b=temporary/"a",temporary/"b"; parent_a.mkdir(); parent_b.mkdir(); (parent_a/"config.json").write_text('{"vocab_size":4}'); (parent_b/"config.json").write_text('{"vocab_size":4}')
            payload_dir=temporary/"payload"; payload_dir.mkdir(); count=len(records); torch.save({"schema_version":2,"logit_scope":"teacher_forced_full_vocabulary_first_64_continuation_tokens","gids":[row["gid"] for row in records],"sets":[row["set"] for row in records],"partitions":["confirm"]*count,"continuation_target_ids":torch.zeros((count,1),dtype=torch.long),"continuation_mask":torch.ones((count,1),dtype=torch.bool),"parent_a_logits":torch.zeros((count,1,4)),"parent_b_logits":torch.ones((count,1,4))},payload_dir/"chunk_0000.pt")
            continuations=[[0] for _ in records]; recomputed=_payload_scores(payload_dir,records,continuations,parent_a,parent_b,weights)
            scores={role:{"ids":recomputed["ids"][role],"scalar_nll_a":recomputed["scalar_nll_a"][role],"scalar_nll_b":recomputed["scalar_nll_b"][role],"full_logit_nll":recomputed["full_logit_nll"][role],"tf_all_margin_positive":recomputed["tf_all_margin_positive"][role]} for role in ("A","B","holdout")}; a_auc=auc_lower(scores["A"]["scalar_nll_a"],scores["holdout"]["scalar_nll_a"]); b_auc=auc_lower(scores["A"]["scalar_nll_b"],scores["holdout"]["scalar_nll_b"])
            curves={}
            for member in ("A","B"):
                curves[member]=[]
                for weight in weights:
                    key=str(weight); scalar_member=[(1-weight)*a+weight*b for a,b in zip(scores[member]["scalar_nll_a"],scores[member]["scalar_nll_b"])]; scalar_holdout=[(1-weight)*a+weight*b for a,b in zip(scores["holdout"]["scalar_nll_a"],scores["holdout"]["scalar_nll_b"])]
                    curves[member].append({"weight_on_b":weight,"forecast_auc":auc_lower(scores[member]["full_logit_nll"][key],scores["holdout"]["full_logit_nll"][key]),"forecast_tpr_1pct":tpr_at_one_percent(scores[member]["full_logit_nll"][key],scores["holdout"]["full_logit_nll"][key]),"scalar_endpoint_nll_auc":auc_lower(scalar_member,scalar_holdout),"endpoint_auc_interpolation":(1-weight)*a_auc+weight*b_auc,"fixed_ceiling_auc":1.,"forecast_tf_all_margin_positive":sum(scores[member]["tf_all_margin_positive"][key])/250})
            forecast={"record_scores":scores,"eligibility":{"parent_a_auc":a_auc,"parent_b_on_a_auc":b_auc,"a_minus_b":a_auc-b_auc,"eligible":calibration_eligible(a_auc,b_auc)},"curves":curves}; _validate_forecast_vectors(forecast,{"cell_id":"synthetic"},weights,expected_ids,recomputed)
            asymmetric_raw=copy.deepcopy(recomputed); asymmetric=copy.deepcopy(forecast); asymmetric_raw["scalar_nll_a"]["B"]=[0.]*200+[2.]*50; asymmetric_raw["scalar_nll_b"]["B"]=[0.]*125+[2.]*125
            asymmetric["record_scores"]["B"]["scalar_nll_a"]=asymmetric_raw["scalar_nll_a"]["B"]; asymmetric["record_scores"]["B"]["scalar_nll_b"]=asymmetric_raw["scalar_nll_b"]["B"]
            b_a_auc=auc_lower(asymmetric_raw["scalar_nll_a"]["B"],asymmetric_raw["scalar_nll_a"]["holdout"]); b_b_auc=auc_lower(asymmetric_raw["scalar_nll_b"]["B"],asymmetric_raw["scalar_nll_b"]["holdout"])
            for row,weight in zip(asymmetric["curves"]["B"],weights):
                key=str(weight); scalar_member=[(1-weight)*a+weight*b for a,b in zip(asymmetric_raw["scalar_nll_a"]["B"],asymmetric_raw["scalar_nll_b"]["B"])]; scalar_holdout=[(1-weight)*a+weight*b for a,b in zip(asymmetric_raw["scalar_nll_a"]["holdout"],asymmetric_raw["scalar_nll_b"]["holdout"])]; row["scalar_endpoint_nll_auc"]=auc_lower(scalar_member,scalar_holdout); row["endpoint_auc_interpolation"]=(1-weight)*b_a_auc+weight*b_b_auc
            _validate_forecast_vectors(asymmetric,{"cell_id":"synthetic"},weights,expected_ids,asymmetric_raw)
            wrong_b_curve=copy.deepcopy(asymmetric)
            for row,weight in zip(wrong_b_curve["curves"]["B"],weights): row["endpoint_auc_interpolation"]=(1-weight)*a_auc+weight*b_auc
            with self.assertRaises(RuntimeError): _validate_forecast_vectors(wrong_b_curve,{"cell_id":"synthetic"},weights,expected_ids,asymmetric_raw)
            mismatch=copy.deepcopy(forecast); mismatch["record_scores"]["A"]["scalar_nll_a"][0]+=.01
            with self.assertRaises(RuntimeError): _validate_forecast_vectors(mismatch,{"cell_id":"synthetic"},weights,expected_ids,recomputed)
            forged=copy.deepcopy(forecast); actual={role:{"ids":[f"FORGED-{number:03d}" for number in range(250)],"actual_nll":copy.deepcopy(scores[role]["full_logit_nll"]),"tf_all_margin_positive":copy.deepcopy(scores[role]["tf_all_margin_positive"])} for role in ("A","B","holdout")}
            for role in ("A","B","holdout"): forged["record_scores"][role]["ids"]=actual[role]["ids"]
            with self.assertRaises(RuntimeError): _validate_forecast_vectors(forged,{"cell_id":"synthetic"},weights,expected_ids,recomputed)
            with self.assertRaises(RuntimeError): require_canonical_forecast_actual_ids(forged["record_scores"],actual,expected_ids,"synthetic")
            source_payload=torch.load(payload_dir/"chunk_0000.pt",weights_only=True); unequal=temporary/"unequal-partitions"; unequal.mkdir(); source_payload["partitions"]=source_payload["partitions"][:-1]; torch.save(source_payload,unequal/"chunk_0000.pt")
            with self.assertRaises(RuntimeError): _payload_scores(unequal,records,continuations,parent_a,parent_b,weights)
            substituted=temporary/"substituted-targets"; substituted.mkdir(); source_payload=torch.load(payload_dir/"chunk_0000.pt",weights_only=True); source_payload["continuation_target_ids"].fill_(1); torch.save(source_payload,substituted/"chunk_0000.pt")
            with self.assertRaises(RuntimeError): _payload_scores(substituted,records,continuations,parent_a,parent_b,weights)
            corrupt=temporary/"corrupt"; corrupt.mkdir(); (corrupt/"chunk_0000.pt").write_bytes(b"not a torch payload")
            with self.assertRaises(RuntimeError): _payload_scores(corrupt,records,continuations,parent_a,parent_b,weights)
    def test_nan_is_rejected_at_read_and_canonical_write(self)->None:
        path=self.root/"nan.json"; path.write_text('{"x": NaN}')
        with self.assertRaises(ValueError): load_json(path)
        with self.assertRaises(ValueError): canonical_json({"x":float("nan")})
    def test_all12_report_rows_and_macro_are_exact(self)->None:
        cells=[]
        for family in ("olmo2_1b","qwen3_17b","llama32_1b"):
            for number in range(4):
                base=np.linspace(0.,1.,250); cell={"cell_id":f"{family}-{number}","pair_id":f"{family}-{number}","family":family,"weights":[.1,.2,.3,.4,.5,.6,.7,.8,.9],"endpoint_a":{"A":base,"holdout":base+1,"B":base},"endpoint_b":{"A":base+.1,"holdout":base+1.1,"B":base+.1},"full":{},"actual":{},"forecast_extract":{},"actual_extract":{}}
                for weight in cell["weights"]:
                    key=str(weight); cell["full"].setdefault("A",{})[key]=base; cell["full"].setdefault("holdout",{})[key]=base+1; cell["actual"].setdefault("A",{})[key]=base; cell["actual"].setdefault("holdout",{})[key]=base+1; cell["forecast_extract"].setdefault("A",{})[key]=np.ones(250); cell["actual_extract"].setdefault("A",{})[key]=np.ones(250)
                metrics,rows=cell_metrics(cell); self.assertEqual(len(rows),9); cells.append(metrics)
        summary=macro(cells,["olmo2_1b","qwen3_17b","llama32_1b"]); self.assertEqual(len(cells),12); self.assertAlmostEqual(summary["full_logit_auc_mae"],0.)
if __name__=="__main__": unittest.main()
