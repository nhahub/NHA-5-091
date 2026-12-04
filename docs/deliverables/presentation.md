# Presentation and infographic

- **PowerPoint deck (51 slides, speaker notes with likely questions on every slide):**
  [amlab-presentation.pptx](amlab-presentation.pptx). 38 main slides plus a 13-slide backup
  section of answers to likely reviewer questions.
- **Earlier web deck (30 slides):** https://claude.ai/artifact/BkYcg1ouYAYrfVQUooRp4T
- **Project infographic:** [infographic.png](infographic.png) (2560 × 1440). Its source is [infographic.html](infographic.html):
  edit that file and re-render the PNG with headless Chrome:

```bash
chrome --headless=new --hide-scrollbars --window-size=1920,1080 --force-device-scale-factor=1.3333 \
  --screenshot=infographic.png file:///<path>/docs/deliverables/infographic.html
```

## Outline (about 35 minutes plus questions)

| Part | Slides | Time | Content |
|---|---|---|---|
| 1. The problem | 1–7 | 5 min | Cover, agenda, six ways a score lies, a real run (claimed 0.90, real 0.36), glossary, the idea (validity by construction), research question and hypotheses H1–H4 |
| 2. The system | 8–19 | 12 min | Architecture layers, **the full pipeline of one run**, **the LangGraph state graph**, **how the two agents interact (sequence)**, the Experimenter, the Critic, free-form vs guarded mode, sandbox isolation, gates G0–G8, the verdict flow, the hash-chained ledger |
| 3. The experiment | 20–24 | 5 min | Benchmark with planted faults and oracle sets, the 2 × 2 design, technology stack, engineering quality |
| 4. The results | 25–32 | 7 min | What the results are based on, invalid acceptance by configuration, paired comparisons, hypotheses checked, benchmark fairness (C0g), claim error, cost |
| 5. Product and close | 33–38 | 5 min + demo | Client app, live demo plan, challenges, limitations and next steps, summary |
| Backup | 39–51 | on request | Q1 hidden test set vs oracle · Q2 splits and lockbox · Q3 risky columns · Q4 thresholds · Q5 who chooses the experiments · Q6 which models · Q7 GPU · Q8 failure handling · Q9 statistics · Q10 one model and reproducibility · Q11 optional features · Q12 can it still cheat |

## Demo checklist

1. `uvicorn apps.dashboard.app:app --host 127.0.0.1 --port 8000` and open `http://127.0.0.1:8000/`.
2. Upload a CSV with a leaky column, write the goal, choose **Fast and cheap**.
3. Show the live build, the verdict and the promised versus real score.
4. Open `/lab` and replay a recorded C2 and C4 run on the same instance.
5. Fallback if the provider is slow or out of quota: the recorded replay only.

## Results status

The results slides use the **final** analysis: 140 valid runs (seed 0 on all 12
instances, and seed 1 on 8). Docker was down while the matrix resumed, so 92 runs
ended without a model and are void; they are left out, not rerun. Details:
[../results/final/report.md](../results/final/report.md).
