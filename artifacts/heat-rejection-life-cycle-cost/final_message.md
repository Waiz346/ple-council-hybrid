The condenser water heat rejection replacement package for the Papago Federal Center (CUP, ANNEX, and LAB plants) has been completed, verified, and packaged into:

- `/filesystem/final_batch4__mechanical_task3_ct_heat_lcc__blind/output/submission.zip` (107,994 bytes)

### Contents of `submission.zip`
1. `CT_SCHEDULE_CUP.dxf`, `CT_SCHEDULE_ANNEX.dxf`, `CT_SCHEDULE_LAB.dxf` — Cooling tower schedule sheets and roof layouts in `M-401 RevC` coordinates (ft), with layers `M-CTWR-SCHD`, `M-CTWR-PLAN`, and `G-TBLK` (`REVISION C`).
2. `CT_CALC_CUP.xlsx`, `CT_CALC_ANNEX.xlsx`, `CT_CALC_LAB.xlsx` — Five-sheet calculation workbooks (`DesignPoint`, `OffDesign` [180 scenario bins summing to 8,760 hours], `WaterBalance`, `Energy`, `LifeCycleCost`).
3. `constraint_register.csv` — 41 requirement entries citing governing adopted project documents and clauses, with zero superseded/cancelled/non-applicable authorities.
4. `design_basis.md` — Document hierarchy, conflict resolutions (`CONFLICT 1..3`), calculation methodology, margins, and governing constraint declarations (`GOVERNING CONSTRAINT {CUP,ANNEX,LAB}`).

---

### Selected Plant Designs & Key Computed Values

| Parameter | CUP | ANNEX | LAB |
|---|---:|---:|---:|
| Cell Model & Count | `4 × CTX-0600-S` | `4 × CTX-0600-S` | `3 × CTX-0900-H` |
| Motor / Material / Drift | `20 HP TEFC 91.7%` / `SS-304` / `DE-2 (0.002%)` | `20 HP TEFC 91.7%` / `SS-304` / `DE-2 (0.002%)` | `20 HP TEFC 91.7%` / `SS-304` / `DE-2 (0.002%)` |
| `CWFlow_gpm` (`GPM` / cell) | `1,800 gpm` (`450 gpm`) | `1,800 gpm` (`450 gpm`) | `2,025 gpm` (`675 gpm`) |
| `WaterFlowRatio` | `0.7500` | `0.7500` | `0.7500` |
| `DesignWetBulb_F` | `80.0 °F` | `80.0 °F` | `80.0 °F` |
| `DesignLoad_tons` / `HeatRejection_BTUH` | `820 tons` / `11,955,600 BTUH` | `880 tons` / `12,830,400 BTUH` | `1,070 tons` / `15,600,600 BTUH` |
| Scheduled `CWSDESIGN` / Achieved `CWS_F` | `86.0 °F` / `85.36 °F` | `86.0 °F` / `85.69 °F` | `86.5 °F` / `85.99 °F` |
| `Range_F` / `Approach_F` (achieved) | `13.28 °F` / `5.36 °F` | `14.26 °F` / `5.69 °F` | `15.41 °F` / `5.99 °F` |
| Reset (`CWSMIN` / `CWSOFFSET`) | `65.5 °F` / `11.5 °F` | `79.5 °F` / `11.5 °F` | `58.0 °F` / `9.5 °F` |
| `RedundancyCapacity_tons` (`81.0 °F` WB, N−1) | `917.82 tons` (`87.85 °F` CWS) | `945.88 tons` (`88.34 °F` CWS) | `1,233.85 tons` (`90.18 °F` CWS) |
| `COC` / `MaxAllowableCOC` (`PSI >= 5.60`) | `4.14` / `4.1421` (`PSI 5.6004`) | `4.00` / `4.0009` (`PSI 5.6002`) | `3.87` / `3.8794` (`PSI 5.6019`) |
| `AnnualMakeup_kgal` / Limit (`SATURATED-EXIT`) | `9,564.37` / `10,300 kgal` | `12,577.77` / `12,600 kgal` | `16,780.51` / `17,400 kgal` |
| `PeakDayMakeup_gal` / Limit | `49,034` / `58,000 gal/day` | `52,972` / `62,000 gal/day` | `71,571` / `80,000 gal/day` |
| `AnnualPlantEnergy_kWh` | `1,978,349 kWh` | `2,718,916 kWh` | `2,844,104 kWh` |
| `PeakCoincidentDemand_kW` / `MCCSpareCapacity_kW` | `515.07` / `528.00 kW` | `570.73` / `590.00 kW` | `637.86` / `641.14 kW` |
| `Investment_USD` | `$786,200.00` | `$786,200.00` | `$926,220.00` |
| `LCC_USD` | `$5,645,534.75` | `$7,639,730.53` | `$7,771,738.69` |
| `BasicDesignLCC_USD` | `$5,891,327.22` | `$7,900,807.94` | `$8,064,175.76` |
| `NetSavings_USD` | `$245,792.47` | `$261,077.41` | `$292,437.07` |
| Governing Constraint (relative margin) | `electrical capacity (0.0245)` | `water allocation (0.0018)` | `electrical capacity (0.0051)` |

---

### Compliance Decisions & Verification Summary
- **Climate & Freeze Protection**: Phoenix Sky Harbor 2022–2024 `FM-15`/`FM-16` records give `97,264.1 Pa` mean station pressure, `WBDESIGN = 80.0 °F` (`UFC 3-410-01 2-4.2.4`), `RedundancyWetBulb_F = 81.0 °F` (`PBS-P100 5.1.3` / `RFI-031`), and `DryBulb996_F = 41.0 °F` (`> 32 °F`, so `BASINHEATER = NO`).
- **Conflict Resolutions**: Adopted `DC-02 Rev 3` / `M-401 Rev C` / `E-601 Rev C` / `S-401 Rev C` / `RFI-031` / `RFI-034`, `PBS-P100` Section 5.3.3.11 + `23 65 00` (`SS-304` over `G-235`), and `10 CFR 431.25(h) Table 5` (`91.7%` premium efficiency for 20 HP 6-pole TEFC motors).
- **Water Balance & LCC Basis**: `SATURATED-EXIT` evaporation formulation used consistently across water balance, allocation checks, and `EC-01` water cost pricing. Federal LCC parameters (`d = 0.03`, 1-year construction + 25-year service = 26-year study period, `UPVStarElectricity = 15.335223`, `UPVStarWater = 21.782013`, `UPVNonFuel = 16.905969`, `$60,000`/plant controls per `VD-05 Installation`) verified across all three plants.
- **Audit**: `audit_deliverables` passed with zero issues on `output/submission.zip` and all 8 constituent files, and `snapshot_incumbent` backed up the verified archive.
- **MCP Actions**: None used.