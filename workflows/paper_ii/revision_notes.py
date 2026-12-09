"""Review evidence for the old slice and machine-readable scientific bindings."""
import csv
from revision_data import BLIND, FULL, OUT, read

def audit_notes():
    r=read(OUT/"old_slice.json"); mc=read(OUT/"mock_support_population.json")
    dev=read(OUT/"development_edges.json")
    with (OUT/"old_slice_rows.csv").open() as f: rows=list(csv.DictReader(f))[:10]
    lines=[r"\subsection*{Boundary checks on the previous slice}",
        r"Of the 1,764 parent Bright entries with a recorded redshift in the slice, 1,749 pass the spectroscopic cuts. All 1,749 have target-coordinate support. For 81 the centre of the enclosing Cartesian cell falls outside the cap mask. The remaining 1,668 have a posterior. At RA $135$--$136^\circ$ there are no counted randoms or parents. At $136$--$137^\circ$ one occupied pixel contributes only 20 randoms and there are no parents. Coverage accounts for these gaps. Where randoms are abundant, the counts alone cannot separate cosmic structure, targeting and spectroscopic selection.",
        r"In $0.155\le z<0.156$ the old strip contains 43 galaxies with 43 distinct unrounded redshifts. The adjacent degree to the north contains 74 distinct redshifts in the same bin. The southern degree contains no galaxies in that bin and only six in the full redshift interval. The apparent horizontal feature survives the use of catalogue redshifts. The two slices have different sampling densities, so this check does not identify the cause.",
        r"\begin{center}\small\begin{tabular}{r r r r r r c c}\hline",
        r"TARGETID & RA ($^\circ$) & Dec ($^\circ$) & $z$ & Target pixel & Centre pixel & Target & Centre\\\hline"]
    for row in rows:
        lines.append("{} & {:.5f} & {:.5f} & {:.8f} & {} & {} & {} & {} ".format(row["TARGETID"],float(row["RA"]),float(row["DEC"]),float(row["Z_not4clus"]),row["target_pixel"],row["centre_pixel"],row["target_supported"],row["posterior_reported"])+r"\\")
    lines += [r"\hline\end{tabular}\end{center}",r"All ten targets are in the NGC. The pixel fields are HEALPix RING indices at $N_{\rm side}=256$. The last two columns give angular target support and the deployed cell-centre decision. Full-precision row values and the RA-binned counts are supplied as CSV files.",
        r"\subsection*{Development mocks}",
        r"The same cell-centre rule reproduces the archived support flag for every active parent in ph006, ph012 and ph013. The counts below are unweighted. The outcome is target-coordinate angular support with a centre outside the reporting domain.",
        r"\begin{center}\small\begin{tabular}{l r r r}\hline Phase & Active parents & Target in, centre out & Such rows in frozen draw sample\\\hline"]
    for ph,d in mc.items():
        n=dev["phases"][ph]["groups"]["target1_centre0"]["n"]
        lines.append(f"{ph} & {d['n']:,} & {d['cross_target_by_centre_false_true'][1][0]:,} & {n} "+r"\\")
    lines += [r"\hline\end{tabular}\end{center}",r"The development table applies centre support before sampling. The archived adopted-fold draws therefore cannot test calibration for the omitted edge galaxies. An edge evaluation would require replaying the frozen fold encoder and posterior on those parent IDs, joining the true mock eigenvalues and comparing errors and coverage with supported controls matched in phase, redshift and local tracer abundance. Independent spatial blocks would be needed for uncertainties. These results do not quantify DESI coverage."]
    (OUT/"boundary_review.tex").write_text("\n\n".join(lines).replace("\\hline\n\n","\\hline\n").replace("\\\\\n\n","\\\\\n")+"\n")


def bindings():
    return dict(
        encoder=dict(checkpoint_record="encoder_manifest.json",stored_stack=["CIC count","apodized exposure","binary exposure","response basis 0","response basis 1","response basis 2","radial bin"],
                     deployed_order=["fold-standardised log1p count","clipped expm1 log ratio","apodized exposure"],
                     challenger="separate December survey-sampling interventions and training; no challenger weights, selection or posterior draws used",
                     core_select="NGC core centres ordered by distance to RA=145, Dec=-3, z=0.17. Require +X neighbour, supported target nearest core centre, and the target's native XY plane with binary exposure fraction (0.15,0.85) inside core."),
        observation_audit=dict(raw_catalogue=str(FULL),quality="(BGS_TARGET & 2) != 0, ZWARN=0, SPECTYPE=GALAXY, DELTACHI2>=25; unrounded Z_not4clus",
                     randoms="raw_counts_by_domain, all 18 Loa full HPmapcut randoms, NGC; binned by pixel-centre RA/Dec",
                     parent="Bright rows with available Z_not4clus in range, plus angular parent counts at all z in CSV; missing redshifts cannot assign shell membership",
                     metric="count of archived eligible parent IDs per target/centre support state",split_type="active phase parent census, both caps",phase_set="ph006,ph012,ph013 reported separately",z_range="[0.01,0.55)",artifact_id="mock_support_population.json",
                     archive_check="adopted-fold draws of frozen checkpoint, locked development rows, lowz_development_table.py filters centre support before selection; later sampling replay restricted to supported rows"),
        calibration=dict(metric="rank histogram, KS and TARP departures",split_type="truth-eligible frozen blind per-phase rows; TARP first 10000",phase_set="ph018, ph019 separately",z_range="[0.01,0.55)",artifact_id=str(BLIND/"readout/BLIND_RESULT.json")),
        probabilities=dict(metric="class-wise natural-weight reliability",split_type="frozen blind eligible rows",phase_set="ph018, ph019 separately",z_range="[0.01,0.55)",artifact_id="blind_readout.json"),
        documents=dict(algorithm="workflows/sbi/p12a_blind_v2_readout.py",validation_figures="revision_validation.py",source_table="encoder_inputs_template.tex"))
