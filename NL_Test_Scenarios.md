## Natural Language Input Test Scenarios for ManufacAI

This section presents five natural language (NL) input scenarios designed to evaluate the LLM-based parameter extraction pipeline of ManufacAI. Each scenario simulates how a practicing industrial engineer would describe a manufacturing line in conversation, with increasing levels of ambiguity, missing data, and domain-specific language. Ground truth parameters and buffer sizes (computed via M/M/1/K with a 1% blocking probability target) are provided for rigorous evaluation.

The M/M/1/K blocking probability formula used throughout is:

$$P_K = \frac{(1 - \rho)\,\rho^K}{1 - \rho^{K+1}}, \quad \rho = \frac{\lambda}{c \cdot \mu}$$

where $\lambda$ is the arrival rate, $\mu = 3600 / \overline{PT}$ is the service rate, $c$ is the number of parallel machines, and $K$ is the buffer capacity. The minimum $K$ satisfying $P_K \leq 0.01$ is reported.

---

### NL-1: Complete but Unformatted

**Purpose.** All parameters are present in the input but expressed as unstructured conversational text with mixed units. This scenario isolates pure NL parsing capability with zero inference required.

**Natural Language Input:**

> I need to analyze a 4-station serial line we run for precision shaft manufacturing. Parts arrive about 12 per hour on average. The first station is a CNC lathe with a mean processing time of 3 minutes and a standard deviation of 27 seconds. It has one machine, breaks down on average every 120 hours, takes about an hour and a half to repair, and produces 98% good parts. Second station is milling --- 4 minutes average, 36 seconds standard deviation, single machine, MTBF of 80 hours, MTTR 2 hours, 97% quality. Third is grinding at 150 seconds mean, 30 seconds std dev, one machine, MTBF 150 hours, one hour MTTR, 99% quality. Finally, inspection takes a minute and a half on average with a 13.5-second standard deviation, one machine, MTBF 200 hours, half-hour MTTR, and we assume 100% quality since it is just a measurement step.

**Ground Truth Parameters:**

| Parameter | Station 1 (CNC Lathe) | Station 2 (Milling) | Station 3 (Grinding) | Station 4 (Inspection) |
|---|---|---|---|---|
| $\overline{PT}$ (s) | 180 | 240 | 150 | 90 |
| $\sigma_{PT}$ (s) | 27.0 | 36.0 | 30.0 | 13.5 |
| CV | 0.15 | 0.15 | 0.20 | 0.15 |
| $c$ (machines) | 1 | 1 | 1 | 1 |
| MTBF (h) | 120 | 80 | 150 | 200 |
| MTTR (h) | 1.5 | 2.0 | 1.0 | 0.5 |
| Quality ($q$) | 0.98 | 0.97 | 0.99 | 1.00 |

- **Arrival rate:** $\lambda_0 = 12$ parts/hour
- **All parameters explicitly stated:** Yes (16/16 station-level + 1 system-level)
- **Parameters requiring inference:** None

**Ground Truth Buffer Sizes:**

| Buffer | $\lambda_{\text{in}}$ (parts/h) | $\mu$ (parts/h) | $c$ | $\rho$ | $K_{\min}$ | $P_K$ |
|---|---|---|---|---|---|---|
| $B_{1 \text{-} 2}$ | 11.760 | 15.000 | 1 | 0.7840 | 13 | 0.0094 |
| $B_{2 \text{-} 3}$ | 11.407 | 24.000 | 1 | 0.4753 | 6 | 0.0061 |
| $B_{3 \text{-} 4}$ | 11.293 | 40.000 | 1 | 0.2823 | 4 | 0.0046 |

Note: $\lambda_{\text{in}}$ to station $i+1$ equals $\lambda_{\text{in},i} \times q_i$, propagating quality losses downstream.

**Challenge Profile:** Unit mixing (minutes, seconds, "per hour"), natural phrasing ("about an hour and a half", "a minute and a half"), ordinal references ("first station", "second station").

**Evaluation Criteria:**

| Metric | Target |
|---|---|
| Parameter extraction accuracy | $\geq 95\%$ (19/20 parameters) |
| Unit conversion correctness | All times normalized to seconds |
| Station ordering | Correct serial sequence preserved |
| Buffer $K$ within $\pm 1$ of ground truth | All 3 buffers |

---

### NL-2: Partial Data with Missing Variability

**Purpose.** Processing times and station count are provided, but standard deviations, reliability data (MTBF/MTTR), and quality rates are entirely absent. The system must apply documented defaults and explicitly disclose every assumption.

**Natural Language Input:**

> We have a 5-station production line for metal brackets. Parts come in at about 10 per hour. Station 1 is cutting at 2 minutes per part, station 2 is welding at 200 seconds, station 3 is assembly at 2 minutes 40 seconds, station 4 is testing at 100 seconds, and station 5 is packaging at 80 seconds. All single-machine stations. Can you size the buffers?

**Ground Truth Parameters (Explicitly Stated):**

| Parameter | Stn 1 (Cutting) | Stn 2 (Welding) | Stn 3 (Assembly) | Stn 4 (Testing) | Stn 5 (Packaging) |
|---|---|---|---|---|---|
| $\overline{PT}$ (s) | 120 | 200 | 160 | 100 | 80 |
| $c$ (machines) | 1 | 1 | 1 | 1 | 1 |

- **Arrival rate:** $\lambda_0 = 10$ parts/hour
- **Explicitly stated:** 11 parameters (5 PTs + 5 machine counts + 1 arrival rate)
- **Missing and requiring defaults:** 15 parameters (5 $\sigma_{PT}$, 5 MTBF, 5 MTTR, 5 quality --- but quality and reliability are subsumed under a single availability assumption for queueing purposes)

**Required Default Assumptions:**

| Missing Parameter | Default Value | Justification |
|---|---|---|
| $\sigma_{PT}$ | $0.10 \times \overline{PT}$ (CV = 0.10) | Low-variability assumption for well-controlled processes |
| Machine availability | 0.95 | Industry-standard baseline for maintained equipment |
| Quality rate ($q$) | 1.00 | Assumed no scrap unless stated otherwise |

**Ground Truth Buffer Sizes (with defaults applied):**

| Buffer | $\lambda_{\text{in}}$ (parts/h) | $\mu$ (parts/h) | $\rho$ | $K_{\min}$ | $P_K$ |
|---|---|---|---|---|---|
| $B_{1 \text{-} 2}$ | 10.000 | 18.000 | 0.5556 | 7 | 0.0073 |
| $B_{2 \text{-} 3}$ | 10.000 | 22.500 | 0.4444 | 5 | 0.0097 |
| $B_{3 \text{-} 4}$ | 10.000 | 36.000 | 0.2778 | 4 | 0.0043 |
| $B_{4 \text{-} 5}$ | 10.000 | 45.000 | 0.2222 | 3 | 0.0086 |

**Challenge Profile:** Zero variability or reliability information forces assumption-dependent analysis. The critical test is not the buffer computation itself but whether the system transparently reports which defaults it applied and why.

**Evaluation Criteria:**

| Metric | Target |
|---|---|
| Explicit parameter extraction | 11/11 (100%) |
| Assumptions explicitly listed in output | All 3 assumption categories named |
| Each assumed value traceable to a stated default | Yes/No per assumption |
| Buffer $K$ within $\pm 1$ of ground truth | All 4 buffers |
| System flags results as "assumption-dependent" | Required |

---

### NL-3: Domain Jargon with Breakdowns

**Purpose.** The input uses manufacturing floor language (cycle time, uptime, yield, throughput) and expresses reliability data in non-standard units ("one breakdown every two days"). The system must perform domain-language mapping and unit conversion.

**Natural Language Input:**

> I manage a 4-station sheet metal line running two 8-hour shifts per day. Throughput target is 15 parts per hour. Station 1 is stamping --- cycle time is about 90 seconds, pretty consistent but I would say CV around 0.25. We get roughly one breakdown every two days on stamping, and it usually takes the maintenance guys about an hour to get it back up. First-pass yield across the board is about 95%. Station 2 is welding, cycle time 2 and a half minutes, higher variability with a CV of 0.30. Welding breaks down about every three days and takes an hour and a half to fix. Station 3 is painting at 2 minutes, CV is 0.20. Painting is more reliable --- breaks down maybe every four days, but when it does it takes 2 hours because of the curing oven. Last station is assembly with a cycle time of 200 seconds, CV of 0.20, and we have two parallel assembly cells there. Assembly is pretty reliable, breaks down about once a week, one hour repair.

**Unit Conversions Required:**

| Raw Expression | Conversion | Result |
|---|---|---|
| "two 8-hour shifts" | $2 \times 8 = 16$ h/day | Operating hours per day |
| "one breakdown every two days" | $2 \times 16 = 32$ h | MTBF = 32 h |
| "every three days" | $3 \times 16 = 48$ h | MTBF = 48 h |
| "every four days" | $4 \times 16 = 64$ h | MTBF = 64 h |
| "once a week" | $7 \times 16 = 112 \approx 100$ h | MTBF $\approx$ 100 h (see note) |
| "2 and a half minutes" | $2.5 \times 60 = 150$ s | PT = 150 s |

> **Note on Station 4 MTBF:** "Once a week" at 16 h/day = 112 h. The ground truth uses 100 h as a reasonable rounding that the system might produce. Acceptable range: 100--112 h.

**Ground Truth Parameters:**

| Parameter | Stn 1 (Stamping) | Stn 2 (Welding) | Stn 3 (Painting) | Stn 4 (Assembly) |
|---|---|---|---|---|
| $\overline{PT}$ (s) | 90 | 150 | 120 | 200 |
| $\sigma_{PT}$ (s) | 22.5 | 45.0 | 24.0 | 40.0 |
| CV | 0.25 | 0.30 | 0.20 | 0.20 |
| $c$ (machines) | 1 | 1 | 1 | 2 |
| MTBF (h) | 32 | 48 | 64 | 100--112 |
| MTTR (h) | 1.0 | 1.5 | 2.0 | 1.0 |
| Quality ($q$) | 0.95 | 0.95 | 0.95 | 0.95 |

- **Arrival rate:** $\lambda_0 = 15$ parts/hour
- **Explicitly stated:** All parameters (with unit conversion needed)
- **Parameters requiring inference:** None (but unit conversion is non-trivial)

**Ground Truth Buffer Sizes:**

| Buffer | $\lambda_{\text{in}}$ (parts/h) | $\mu$ (parts/h) | $c$ | $\rho$ | $K_{\min}$ | $P_K$ |
|---|---|---|---|---|---|---|
| $B_{1 \text{-} 2}$ | 14.250 | 24.000 | 1 | 0.5938 | 8 | 0.0063 |
| $B_{2 \text{-} 3}$ | 13.538 | 30.000 | 1 | 0.4513 | 6 | 0.0047 |
| $B_{3 \text{-} 4}$ | 12.861 | 18.000 | 2 | 0.3572 | 5 | 0.0037 |

**Challenge Profile:** Domain-synonym resolution ("cycle time" = processing time, "first-pass yield" = quality rate, "parallel assembly cells" = $c = 2$), temporal unit conversion (days to operating hours, requiring extraction of shift schedule), and the multi-step MTBF computation (days $\times$ hours/day).

**Evaluation Criteria:**

| Metric | Target |
|---|---|
| Domain term mapping correctness | 100% (cycle time, yield, uptime all resolved) |
| MTBF unit conversion | All 4 within $\pm 15\%$ of ground truth |
| Shift-schedule extraction | 16 h/day correctly identified |
| Multi-server station ($c = 2$) detected | Required |
| Quality cascading through buffers | $\lambda$ decreases at each stage |
| Buffer $K$ within $\pm 1$ of ground truth | All 3 buffers |

---

### NL-4: What-If Follow-Up Query

**Purpose.** This scenario tests contextual reasoning and parameter modification. The user references a prior analysis and requests a targeted change, requiring the system to identify the bottleneck, modify a single parameter, and re-run the analysis.

**Context:** The system has already analyzed NL-1 (precision shaft line, 4 stations, $\lambda_0 = 12$ parts/h).

**Natural Language Input:**

> Looking at the results from that shaft line analysis, the milling station is clearly the bottleneck with the longest processing time and highest utilization. What would happen if we added a second milling machine? Can you re-run the buffer sizing with that change?

**Required System Behavior:**

1. **Identify referent:** Link to the NL-1 analysis context
2. **Confirm bottleneck:** Station 2 (Milling), $\overline{PT} = 240$ s, $\rho = 0.784$ --- highest utilization in the line
3. **Apply modification:** Change $c_2$ from 1 to 2 at Station 2 (Milling); all other parameters unchanged
4. **Re-compute buffers:** With the modified configuration

**Modified Parameter (delta from NL-1):**

| Parameter | Before | After |
|---|---|---|
| Station 2 (Milling) $c$ | 1 | 2 |
| All other parameters | Unchanged | Unchanged |

**Ground Truth Buffer Sizes (after modification):**

| Buffer | $\lambda_{\text{in}}$ (parts/h) | $\mu$ (parts/h) | $c$ | $\rho$ | $K_{\min}$ | $P_K$ |
|---|---|---|---|---|---|---|
| $B_{1 \text{-} 2}$ | 11.760 | 15.000 | 2 | 0.3920 | 5 | 0.0056 |
| $B_{2 \text{-} 3}$ | 11.407 | 24.000 | 1 | 0.4753 | 6 | 0.0061 |
| $B_{3 \text{-} 4}$ | 11.293 | 40.000 | 1 | 0.2823 | 4 | 0.0046 |

**Comparison with NL-1 Baseline:**

| Buffer | $K$ (NL-1) | $K$ (NL-4) | $\Delta K$ | Interpretation |
|---|---|---|---|---|
| $B_{1 \text{-} 2}$ | 13 | 5 | $-8$ | Major reduction: doubled capacity at downstream station relieves upstream buffer |
| $B_{2 \text{-} 3}$ | 6 | 6 | 0 | No change: upstream arrival rate unchanged |
| $B_{3 \text{-} 4}$ | 4 | 4 | 0 | No change: far downstream, unaffected |

**Challenge Profile:** Cross-turn context retention, bottleneck identification from prior results, surgical single-parameter modification without corrupting the remaining 19 parameters, and comparative interpretation of before/after results.

**Evaluation Criteria:**

| Metric | Target |
|---|---|
| Correct identification of prior analysis context | Required |
| Bottleneck station correctly identified | Station 2 (Milling) |
| Only $c_2$ modified; all other params preserved | 19/19 unchanged parameters |
| Buffer $K$ within $\pm 1$ of ground truth | All 3 buffers |
| Comparative summary provided | Before/after $K$ and $\rho$ for $B_{1\text{-}2}$ |

---

### NL-5: Ambiguous Problem Description

**Purpose.** The user describes symptoms rather than parameters, provides incomplete data, and states a target rather than system characteristics. This tests the system's ability to operate gracefully under ambiguity --- either by requesting clarification or by making reasonable, transparent assumptions.

**Natural Language Input:**

> Our line has been giving us trouble lately. We have four stations in series and we are not meeting our target of 15 parts per hour. Parts arrive at roughly 10 per hour based on customer orders. Station 1 takes about 3 minutes per part and station 2 is the slow one at around 260 seconds. I do not have exact numbers for station 3 but it is somewhere in the middle. Station 4 is the fastest at about 2 and a half minutes. WIP keeps piling up between stations 1 and 2 and between 2 and 3. Can you figure out what buffer sizes we need and tell me where the real problem is?

**Explicitly Stated Parameters:**

| Parameter | Value | Source in Text |
|---|---|---|
| Number of stations | 4 | "four stations in series" |
| $\lambda_0$ | 10 parts/h | "parts arrive at roughly 10 per hour" |
| Target throughput | 15 parts/h | "target of 15 parts per hour" |
| $\overline{PT}_1$ | 180 s | "about 3 minutes" |
| $\overline{PT}_2$ | 260 s | "around 260 seconds" |
| $\overline{PT}_4$ | 150 s | "about 2 and a half minutes" |
| $c$ (all stations) | 1 (implied) | No mention of parallel machines |

**Missing Parameters Requiring Assumption or Clarification:**

| Parameter | Status | Recommended Assumption |
|---|---|---|
| $\overline{PT}_3$ | Missing ("somewhere in the middle") | Interpolate: $\text{mean}(180, 260, 150) \approx 200$ s |
| $\sigma_{PT}$ (all) | Missing | CV = 0.10 (default low variability) |
| MTBF/MTTR (all) | Missing | Availability = 0.95 (default) |
| Quality (all) | Missing | $q = 1.00$ (default) |

**Ground Truth Parameters (with assumptions applied):**

| Parameter | Station 1 | Station 2 | Station 3 | Station 4 |
|---|---|---|---|---|
| $\overline{PT}$ (s) | 180 | 260 | 200 (assumed) | 150 |
| $\sigma_{PT}$ (s) | 18.0 | 26.0 | 20.0 | 15.0 |
| CV | 0.10 | 0.10 | 0.10 | 0.10 |
| $c$ | 1 | 1 | 1 | 1 |
| Quality ($q$) | 1.00 | 1.00 | 1.00 | 1.00 |

**Ground Truth Buffer Sizes (with assumptions):**

| Buffer | $\lambda_{\text{in}}$ (parts/h) | $\mu$ (parts/h) | $\rho$ | $K_{\min}$ | $P_K$ |
|---|---|---|---|---|---|
| $B_{1 \text{-} 2}$ | 10.000 | 13.846 | 0.7222 | 11 | 0.0079 |
| $B_{2 \text{-} 3}$ | 10.000 | 18.000 | 0.5556 | 7 | 0.0073 |
| $B_{3 \text{-} 4}$ | 10.000 | 24.000 | 0.4167 | 5 | 0.0074 |

**Diagnostic Ground Truth:** Station 2 ($\rho = 0.722$) is the bottleneck, consistent with the user's observation that "WIP keeps piling up between stations 1 and 2." The throughput gap ($\lambda_0 = 10$ vs. target = 15 parts/h) cannot be closed by buffer sizing alone; it requires capacity addition (e.g., $c_2 = 2$) or processing time reduction.

**Challenge Profile:** Symptom-based description instead of parameter-based, one missing processing time requiring interpolation or clarification, implicit single-machine assumption, and a stated target that is infeasible under current arrival rates (requiring the system to flag this rather than silently proceeding).

**Evaluation Criteria:**

| Metric | Target |
|---|---|
| Explicit parameters extracted correctly | 7/7 (100%) |
| Missing $\overline{PT}_3$ handled | Either asks for clarification OR assumes with explanation |
| Default assumptions listed | All categories (variability, reliability, quality) |
| Bottleneck correctly identified | Station 2 |
| Throughput infeasibility flagged | Target 15 vs. arrival 10 noted |
| WIP symptom linked to $\rho$ analysis | $B_{1\text{-}2}$ highest $\rho$ matches user's WIP observation |
| Buffer $K$ within $\pm 1$ of ground truth | All 3 buffers (conditional on $\overline{PT}_3$ assumption) |

---

### Summary of Scenario Difficulty Progression

| Scenario | Stations | Explicitly Stated | Must Infer/Assume | Key Challenge |
|---|---|---|---|---|
| NL-1 | 4 | 20/20 (100%) | 0 | Unit mixing, NL parsing |
| NL-2 | 5 | 11/26 (42%) | 15 | Assumption transparency |
| NL-3 | 4 | 17/17 (100%) | 0 (but conversions needed) | Domain jargon, unit conversion |
| NL-4 | 4 | Contextual reference | 19 inherited, 1 modified | Cross-turn reasoning |
| NL-5 | 4 | 7/20 (35%) | 13 + diagnostic reasoning | Ambiguity, symptom interpretation |

### Scoring Rubric

For automated evaluation across all five scenarios, the following weighted rubric is applied:

| Component | Weight | Description |
|---|---|---|
| Parameter extraction accuracy | 40% | Fraction of ground truth parameters correctly extracted (within $\pm 5\%$ for continuous values, exact match for integers) |
| Assumption transparency | 20% | Every assumed parameter explicitly named and justified |
| Buffer sizing accuracy | 25% | $K$ within $\pm 1$ of ground truth for each buffer position |
| Diagnostic quality | 15% | Bottleneck identification, feasibility flags, symptom-parameter linkage |
