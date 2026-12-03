# Presentation and infographic

- **Slide deck (30 slides, speaker notes on every slide):** https://claude.ai/artifact/BkYcg1ouYAYrfVQUooRp4T
  It can be exported to PowerPoint or PDF from the deck viewer.
- **Project infographic:** [infographic.png](infographic.png) (2560 × 1440). Its source is [infographic.html](infographic.html):
  edit that file and re-render the PNG with headless Chrome:

```bash
chrome --headless=new --hide-scrollbars --window-size=1920,1080 --force-device-scale-factor=1.3333 \
  --screenshot=infographic.png file:///<path>/docs/deliverables/infographic.html
```

## Outline (about 30 minutes plus questions)

| Part | Slides | Time | Content |
|---|---|---|---|
| 1. The problem | 1–7 | 5 min | Cover, agenda, six ways a score lies, a real run (claimed 0.90, real 0.36), glossary, the idea (validity by construction), research question and hypotheses H1–H4 |
| 2. The system | 8–14 | 10 min | Architecture, LangGraph loop, Experimenter and Critic, sandbox isolation, gates G0–G8, verdicts, hash-chained ledger |
| 3. The experiment | 15–18 | 5 min | Benchmark with planted faults and oracle sets, the C2–C5 design, technology stack, engineering quality |
| 4. The results | 19–25 | 7 min | Status, invalid acceptance by configuration, paired comparisons, hypotheses checked, benchmark fairness (C0g), claim error, cost |
| 5. Product and close | 26–30 | 5 min + demo | Client app, live demo plan, challenges, limitations and next steps, summary |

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
