"""Offline aggregation of committed Actor4 score bundles (never run the trainer)."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

from actor4_eval import (COLUMNS, DEV, HELD, METRICS, PROTOCOL, REPO, TRAIN, child, digest, dump, frames_ok,
                        load, output_path, sha)

PHASES = (("all",74,115),("74-81",74,81),("82-102",82,102),("103-115",103,115))


def write_csv(path, fields, rows):
    with path.open("x",newline="",encoding="utf-8") as stream:
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def capture_telemetry(run):
    def find_files(pattern):
        return sorted(run.glob(pattern))
    groups = {
        "training_curves":find_files("stage2/train_log.jsonl")+find_files("motion/curve.jsonl"),
        "motion_triggers":find_files("motion/frame_*.json"),
        "binding_triggers":find_files("binding_steps.jsonl"),
        "binding_gradients":find_files("binding_gradients.jsonl")+find_files("binding_rgb_gradients.jsonl"),
        "cache_resources":find_files("cache.json"),
    }
    result = {}
    def reject(token):
        raise ValueError("Non-finite training telemetry: " + token)
    for name, paths in groups.items():
        entries = []
        for p in paths:
            rel = p.relative_to(run).as_posix()
            path = child(run,rel)
            h = sha(path)
            with path.open(encoding="utf-8-sig") as f:
                data = ([json.loads(line,parse_constant=reject) for line in f] if path.suffix==".jsonl"
                        else json.load(f,parse_constant=reject))
            if sha(path) != h:
                raise ValueError("Telemetry changed while being read: "+rel)
            entries.append(dict(path=rel,sha256=h,data=data))
        result[name] = entries or None
    return result


def read_scores(directory):
    manifest = load(directory/"score_manifest.json")
    sig = manifest.pop("signature")
    if sig != digest(manifest) or manifest["schema"] != PROTOCOL:
        raise ValueError("Changed/unsupported score manifest")
    if (manifest["train"],manifest["development"],manifest["heldout"]) != (list(TRAIN),list(DEV),list(HELD)):
        raise ValueError("Forbidden split in archived score bundle")
    frames = manifest["frames"]
    frames_ok(frames)
    if set(manifest["artifacts"]) != {"scores.csv","telemetry.json"}:
        raise ValueError("Incomplete archive commit")
    for name,h in manifest["artifacts"].items():
        if sha(child(directory,name)) != h:
            raise ValueError("Score artifact checksum changed: "+name)
    expected = {(f,n) for f in frames for n in DEV}
    if set(manifest["sources"]["gt"]) != {f"{f}/{n}" for f,n in expected}:
        raise ValueError("Incomplete GT provenance")
    rows = {}
    with (directory/"scores.csv").open(newline="",encoding="utf-8") as f:
        table = csv.DictReader(f)
        if tuple(table.fieldnames or []) != COLUMNS:
            raise ValueError("Unrecognized score CSV schema")
        for r in table:
            if None in r or any(v is None for v in r.values()):
                raise ValueError("Invalid row shape")
            key = int(r["frame"]),r["camera"]
            if key not in expected or key in rows:
                raise ValueError("Extraneous/duplicate frame-camera key: "+str(key))
            fg,area = int(r["fg_pixels"]),int(r["image_pixels"])
            if not 0 <= fg <= area or not area:
                raise ValueError("Invalid FG/pixel counts")
            row = dict(frame=key[0],camera=key[1],fg_pixels=fg,image_pixels=area)
            for k in METRICS:
                allowed_null = (k=="lpips" and manifest["lpips"] is None) or (k=="foreground_psnr" and fg==0)
                if allowed_null != (r[k]==""):
                    raise ValueError("Missing or unexpected metric: "+k)
                value = None if allowed_null else float(r[k])
                if value is not None and not math.isfinite(value):
                    raise ValueError("Non-finite metric: "+k)
                row[k] = value
            rows[key] = row
    if set(rows) != expected:
        raise ValueError(f"Incomplete frame x camera grid: {len(rows)} / {len(expected)}")
    return manifest, rows, load(directory/"telemetry.json")


def phase_stats(rows):
    result = []
    for name,lo,hi in PHASES:
        sampled = [r for (f,n),r in rows.items() if lo <= f <= hi]
        metrics = {}
        for k in METRICS:
            values = [r[k] for r in sampled if r[k] is not None]
            metrics[k] = mean(values) if values else None
            metrics[k+"_n"] = len(values)
        fg = sum(r["fg_pixels"] for r in sampled)
        area = sum(r["image_pixels"] for r in sampled)
        result.append(dict(phase=name,n=len(sampled),full_window_n=(hi-lo+1)*len(DEV),
                           fg_pixels=fg,total_pixels=area,fg_pixel_fraction=fg/area if area else None,**metrics))
    return result


def telemetry_index(telem):
    # Expose comparable raw measurements, not a best-group selection or fake GT accuracy.
    summaries = {}
    for key,files in telem.items():
        if files is None:
            summaries[key] = None
            continue
        summaries[key] = [dict(source=item["path"],sha256=item["sha256"],
            records=len(item["data"]) if isinstance(item["data"],list) else 1) for item in files]
    return summaries


def measured_training(telem):
    def records(key):
        for entry in telem.get(key) or []:
            data = entry["data"]
            yield from data if isinstance(data,list) else [data]
    curves, triggered = {}, {}
    motion, bindings = list(records("motion_triggers")), list(records("binding_triggers"))
    rows = list(records("training_curves"))
    for row in rows:
        for label in row.get("labels",[]):
            curves.setdefault(label,[]).append(row)
    checkpoints = {label:dict(samples=len(batch),mean_train_rgb_mae=mean(r["train_rgb_mae"] for r in batch),
        mean_train_rgb_mse=mean(r["train_rgb_mse"] for r in batch),mean_actual_frame_seconds=mean(r["wall_seconds"] for r in batch))
        for label,batch in curves.items() if all("train_rgb_mse" in r and "wall_seconds" in r for r in batch)}
    for field in ("neighbor_prior_rows","own_supported_rows","clipped_rows","operator_changes","dx_applied_changed_rows"):
        active = [r for r in motion if field in r]
        if active:
            triggered[field] = dict(count=sum(r[field] for r in active),points_in_logged_frames=sum(r["points"] for r in active),
                                    records=len(active))
    for field in ("gate_mean","active_fraction","valid_mapping_fraction","dual_low_fraction","delta_K_mean",
                  "bound_offset_ratio_mean","saturated_component_fraction","adjacent_local_residual_change_mean"):
        values = [r[field] for r in bindings if r.get(field) is not None]
        if values:
            triggered[field] = dict(mean_equal_logged_steps=mean(values),records=len(values))
    for field in ("d_minus_a_grad_norm","d_minus_a_relative","mapped_d_minus_x_norm","d_minus_x_grad_norm","arm_minus_a_grad_norm"):
        recorded=[r for r in bindings if field in r]
        valid=[r[field] for r in recorded if r[field] is not None]
        if recorded:
            triggered[field]=dict(mean_equal_logged_steps=mean(valid) if valid else None,records=len(recorded),
                                  valid_steps=len(valid),undefined_steps=len(recorded)-len(valid))
    for field in ("active_d_minus_a_rows","zero_d_minus_a_rows","zero_baseline_rows","mapped_d_minus_x_rows","d_minus_x_active_grad_rows","d_minus_x_zero_grad_rows","arm_minus_a_active_rows"):
        recorded=[r for r in bindings if field in r]
        if recorded:
            triggered[field]=dict(count=sum(r[field] for r in recorded),slots=sum(r["slots"] for r in recorded),
                                  records=len(recorded))
    peaks = [r[k] for r in rows for k in ("cuda_peak_allocated_bytes","cuda_peak_allocated") if k in r]
    wall = [r["run_wall_seconds"] for r in [*motion,*rows] if "run_wall_seconds" in r]
    stage = [r["stage_seconds"] for r in records("cache_resources") if "stage_seconds" in r]
    prior = [r["stage_seconds"] for r in records("shared_warmup_cache_resources") if "stage_seconds" in r]
    return dict(train_curve_by_label=checkpoints or None,mechanism=triggered or None,
        stage_seconds=stage[-1] if stage else None,last_observed_training_clock_seconds=max(wall,default=None),
        training_peak_allocated_bytes=max(peaks,default=None),shared_warmup_seconds=prior[-1] if prior else None,
        paired_layer_support=list(records("paired_layer_support")) or None)


def verified_scorer(env,lpips_active=False):
    from DualRep_Dual.v2.motion_controls import valid_hash
    required={"torch","cuda","gpu","extensions","cudnn","cudnn_enabled","cudnn_tf32","matmul_tf32",
              "float32_precision","deterministic","cudnn_deterministic","cudnn_benchmark","cublas_workspace",
              "compute_capability","ssim_backend","runtime_sha256","runtime_binaries","runtime_platform",
              "mapped_cuda_binaries","cuda_driver_api","scoring_code","scoring_packages"}
    if not isinstance(env,dict) or not required<=env.keys() or not valid_hash(env["runtime_sha256"]):
        return False
    if (not all(isinstance(env[k],str) and env[k] for k in ("torch","cuda","gpu","float32_precision"))
            or type(env["cudnn"]) is not int or not env["compute_capability"]
            or env["ssim_backend"] not in ("torch","fused")
            or not all(type(env[k]) is bool for k in ("cudnn_enabled","cudnn_tf32","matmul_tf32","deterministic","cudnn_deterministic","cudnn_benchmark"))):
        return False
    bins=env["runtime_binaries"]
    if (env["runtime_platform"]!="win32" or not isinstance(bins,dict)
            or not {"torch_cpu.dll","torch_cuda.dll","c10.dll","c10_cuda.dll"}<=bins.keys()
            or not all(valid_hash(h) for h in bins.values())):
        return False
    mapped=env["mapped_cuda_binaries"]
    if (not isinstance(mapped,dict) or not valid_hash(mapped.get("nvcuda.dll"))
            or type(env["cuda_driver_api"]) is not int or env["cuda_driver_api"]<=0
            or not all(any(k.lower().startswith(prefix) and valid_hash(h) for k,h in mapped.items())
                       for prefix in ("cudart","cublas64","cublaslt64","cudnn64"))
            or not all(valid_hash(h) for h in mapped.values())):
        return False
    code,pkg=env["scoring_code"],env["scoring_packages"]
    names={"PIL.Image","PIL._imaging"}
    distributions={"Pillow"}
    if lpips_active:
        names|={"lpips","lpips.lpips","lpips.pretrained_networks","torchvision.models.alexnet","torchvision.models._api"}
        distributions|={"lpips","torchvision"}
    if (not isinstance(code,dict) or not all(valid_hash(code.get(n)) for n in names)
            or not isinstance(pkg,dict) or not all(isinstance(pkg.get(n),str) and pkg[n] for n in distributions)):
        return False
    ext=env["extensions"]
    keys={"diff_gaussian_rasterization._C","simple_knn._C"}
    if env["ssim_backend"]=="fused": keys.add("fused_ssim_cuda")
    return isinstance(ext,dict) and all(valid_hash(ext.get(k)) for k in keys)


def compatibility(left, right):
    reasons = []
    if not left["training_controls_verified"] or not right["training_controls_verified"]:
        reasons.append("missing_signed_training_controls")
    if left["cohort"] != right["cohort"]:
        reasons.append("different_recipe_seed_budget_environment_or_scoring_protocol")
    if not all(v.get("score_environment_verified") for v in (left,right)):
        reasons.append("unverified_scoring_backend")
    a,b = left.get("arm"),right.get("arm")
    if not a or not b:
        reasons.append("missing_signed_joint_skin_group_labels")
    elif a["skins"] is not None and b["skins"] is not None:
        # Conditional M3 contrasts must share precisely the same frozen source and
        # warm state; factorial contrasts across different Joints cannot share those bytes.
        if a["joints"] == b["joints"]:
            l,r = left["lineage"],right["lineage"]
            if l["joints_archive"] != r["joints_archive"] or l["joints_run"] != r["joints_run"]:
                reasons.append("same_joints_arm_but_different_actual_parent")
            if a["skins_kind"] == b["skins_kind"] == "binding-child":
                if not l["warm_sha"] or not l["field_index"] or (l["warm_sha"],l["field_index"]) != (r["warm_sha"],r["field_index"]):
                    reasons.append("different_common_warmup_or_field")
        if a["skins_kind"] != b["skins_kind"]:
            reasons.append("different_branch_vs_native_training_protocol")
    state="not_comparable" if reasons else "matched_controls"
    if not reasons:
        if a["skins"] is None and b["skins"] is None:
            l,r=left.get("motion_prefix"),right.get("motion_prefix")
            controls=("states","graph","frames")
            field_arms={"V+res","G","D","X"}
            if l is None or r is None or any(l[k]!=r[k] for k in controls):
                state="same_recipe_only"
                reasons.append("missing_preintervention_evidence" if l is None or r is None else "different_preintervention_state_or_graph")
            else:
                lf,rf=l.get("first_treatment_field"),r.get("first_treatment_field")
                use_left,use_right=a["joints"] in field_arms,b["joints"] in field_arms
                if (use_left and not lf) or (use_right and not rf):
                    state="same_recipe_only"
                    reasons.append("missing_first_treatment_field")
                elif use_left and use_right and lf!=rf:
                    state="same_recipe_only"
                    reasons.append("different_first_treatment_field")
        elif a["joints"]!=b["joints"] or a["skins_kind"]!="binding-child" or b["skins_kind"]!="binding-child":
            state="same_recipe_only"
            reasons.append("independent_skeletons_or_no_common_skin_fork")
    return dict(left=left["run_signature"],right=right["run_signature"],state=state,reasons=reasons)


def known_original_roots():
    from DualRep_Dual.v2.actor4_contract import source_protected_paths

    leaf = "actor4_bass_v1_074_115"
    roots = set()
    for repo in (REPO, REPO.parent/"DuoGS"):
        history = repo/"output/DualRep_Dual"/leaf
        data = repo/"data/DualGS_Dataset/4K_Actor4_Bass"
        roots.update(p for p in (history,data/leaf,data/"image_white_undistortion") if p.is_dir())
        ring = history/"gap2_roma_init/ring4/data"
        if ring.is_dir():
            try:
                roots.update(source_protected_paths(ring))
            except (OSError, ValueError, KeyError, TypeError):
                # A portable report remains available even without the original
                # dataset; the locally known roots above still cannot be written.
                pass
    return sorted(roots)


def report(args):
    if not (args.scores or args.not_run):
        raise ValueError("Pass at least one --scores or --not-run GROUP=REASON")
    out = output_path(args.out,*known_original_roots(),*(p for p in args.scores if p.exists()))
    items, statuses, failures, table = [], [], [], []
    seen = set()
    cohort_protocols = set()
    combined_telemetry = {}
    for path in args.scores:
        try:
            meta,rows,telem = read_scores(path)
            run = meta["run_signature"]
            if run in seen:
                raise ValueError("Duplicate signed run; never double count the same artifact")
            seen.add(run)
            # Each score set has an explicit identity; incompatible recipes/GT have no pooled average.
            cohort = digest(dict(controls=meta.get("comparison_controls") or {"pre_controls_receipt":run},
                                 **{k:meta[k] for k in ("inputs","sources","scorer","lpips","ssim_fused","frames","environment")}))
            cohort_protocols.add(cohort)
            phases = phase_stats(rows)
            group = meta["group"]
            arm = meta.get("arm")
            if arm:
                short = f"Joints={arm['joints']}; Skins={arm['skins'] or 'N/A'}"
            else:
                short = str(group.get("kind",""))+":"+str(group.get("group",""))+" (pre-lineage receipt)"
            from DualRep_Dual.v2.motion_controls import comparable_prefix
            motion_key="parent_motion_triggers" if arm and arm["skins"] is not None else "motion_triggers"
            prefix=comparable_prefix(meta.get("motion_controls"),telem.get(motion_key))
            items.append(dict(score_environment_verified=verified_scorer(meta.get("environment"),meta["lpips"] is not None),motion_prefix=prefix,
                run_signature=run,group=group,arm=arm,lineage=meta.get("lineage"),cohort=cohort,frames=meta["frames"],
                score_dir=str(path.resolve()),score_manifest_sha256=sha(path/"score_manifest.json"),
                model=meta["model"],environment=meta["environment"],score_resources=meta["score_resources"],
                lpips_unavailable_reason="not requested" if meta["lpips"] is None else None,
                foreground_unavailable_reason="GT foreground mask empty" if any(not r["fg_pixels"] for r in rows.values()) else None,
                training_controls_verified="comparison_controls" in meta,
                training_evidence=telemetry_index(telem),training_summary=measured_training(telem),phases=phases))
            combined_telemetry[run] = telem
            statuses.append(dict(run_signature=run,group=short,state="scored",rows=len(rows)))
            table.extend(dict(run_signature=run,group=short,joints_group=arm["joints"] if arm else None,
                              skins_group=arm["skins"] if arm else None,cohort=cohort,**r) for r in phases)
        except (OSError,ValueError,KeyError,TypeError) as exc:
            # Preserve other independent groups, but never return success or retain this run's metrics.
            failures.append(dict(source=str(path),error=type(exc).__name__+": "+str(exc)))
            statuses.append(dict(source=str(path),state="failed",reason=str(exc)))
    for entry in args.not_run:
        group,sep,reason = entry.partition("=")
        if not (sep and group and reason):
            raise ValueError("--not-run needs GROUP=REASON")
        state=("upstream_failed" if reason.startswith("required-upstream-failed: ") else
               "optional_not_selected" if reason.startswith("optional-unselected: ") else "not_run")
        statuses.append(dict(group=group,state=state,reason=reason))
    out.mkdir(parents=True,exist_ok=False)
    pairs = [compatibility(a,b) for i,a in enumerate(items) for b in items[i+1:]]
    write_csv(out/"results.csv",("run_signature","group","joints_group","skins_group","cohort","phase","n","full_window_n","fg_pixels","total_pixels",
              "fg_pixel_fraction",*(v for k in METRICS for v in (k,k+"_n"))),table)
    dump(out/"training_evidence.json",combined_telemetry)
    dump(out/"summary.json",dict(schema=PROTOCOL,aggregate="arithmetic mean of per-frame/per-camera scores, never pooled between groups",
        internal_views=list(DEV),phases=items,cohorts=len(cohort_protocols),pairwise_controls=pairs,telemetry="training_evidence.json",
        notes=["Image/sample coverage is not physical visibility, surface accuracy, or trajectory accuracy.",
               "Zero samples and unavailable metrics are null; foreground denominator excludes empty masks."]))
    dump(out/"experiment_status.json",dict(report_generated=True,status="failed" if failures or any(s["state"]=="upstream_failed" for s in statuses)
        else "partial" if any(s["state"]=="not_run" for s in statuses) else "completed",
        runs=statuses,scored_runs=len(items),failed_runs=len(failures),not_run=len(args.not_run)))
    notes = ["# 未运行与失败", "", *[f"- {f['source']}: {f['error']}" for f in failures],
             *[f"- {s['group']}：未运行；{s['reason']}" for s in statuses if s["state"] in ("not_run","optional_not_selected")],
             *[f"- {s['group']}：上游失败，{s['reason']}" for s in statuses if s["state"]=="upstream_failed"]]
    if not failures and not args.not_run:
        notes.append("本次报告中没有失败或显式列为未运行的组。")
    (out/"failures.md").write_text("\n".join(notes)+"\n",encoding="utf8")
    lines = ["# Actor4 ring4 内部验证", "",
        "仅使用 3、37、50、56 号内部机位，非正式留出成绩。按帧和机位等权平均；不排序选优。",
        "白底半分辨率；RGB [0,1]，PSNR 的 MSE 下限 1e-12，GT 最小通道 <245/255 定义前景。",
        "SSIM 复用 fast_ssim；LPIPS AlexNet 使用 [-1,1]；未启用或没有有效样本写 NA，不计为 0。",
        "覆盖列为实际帧×机位数 / 完整时间段网格。每个指标的有效数量与前景像素比例见 results.csv。",
        "不同 cohort 不宜直接比较。模型内日志和训练曲线原值见 training_evidence.json；未采集为 null。", "",
        "| 组 | 时间段 | 覆盖 | PSNR | 前景 PSNR | SSIM | LPIPS |",
        "|---|---|---:|---:|---:|---:|---:|"]
    for r in table:
        vals = ["NA" if r[k] is None else f"{r[k]:.5f}" for k in METRICS]
        lines.append("| "+" | ".join([r["group"],r["phase"],f"{r['n']}/{r['full_window_n']}",*vals])+" |")
    for item in items:
        lines += ["",f"**{item['group']}**：评测 {item['score_resources']['score_seconds']:.2f} s，"
                   f"CUDA 评测峰值 allocated {item['score_resources']['score_peak_allocated_bytes']} B。"
                   "不是训练耗时/峰值。"]
        ts = item["training_summary"]
        if not item["training_controls_verified"]:
            lines.append("早期归档未内嵌完整训练对照签名；仅作单组工程记录，不判为可比实验。")
        if ts["train_curve_by_label"]:
            lines.append("训练 RGB MAE（四个训练机位等权，再对已记录帧等权）："+"；".join(
                f"{k}: {v['mean_train_rgb_mae']:.6f}（n={v['samples']}）" for k,v in ts["train_curve_by_label"].items())+"。")
        if ts["mechanism"]:
            lines.append("机制计数、实际分母和适用记录数见 summary.json 的 training_summary.mechanism；不是几何真值。")
        if item["training_evidence"]["training_curves"] is None:
            lines.append("本组未提供训练曲线，不能据此比较初始化或收敛。")
    incompatible = [p for p in pairs if p["state"]=="not_comparable"]
    weak_pairs=[p for p in pairs if p["state"]=="same_recipe_only"]
    if weak_pairs:
        lines+=["","以下仅为同配方比较，未验证严格共同状态；不得作为单变量因果对照："]
        lines+=[f"- {p['left'][:12]} / {p['right'][:12]}: {', '.join(p['reasons'])}" for p in weak_pairs]
    if incompatible:
        lines += ["","以下运行对不满足可比条件；不计算组间差值："]
        lines += [f"- {p['left'][:12]} / {p['right'][:12]}: {', '.join(p['reasons'])}" for p in incompatible]
    lines += ["","各组状态与原因见 experiment_status.json / failures.md。"]
    (out/"results.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    if failures:
        return 2
    # Code 3 is reserved for a successfully written report of a failed/missing
    # required experiment. It is not a training/score success.
    if any(s["state"]=="upstream_failed" for s in statuses) or (not items and args.not_run):
        return 3
    return 0

