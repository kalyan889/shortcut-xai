# Narration Script: Can SHAP Catch a Cheating Clinical Model?

Voiceover for the 17-slide deck, about 1,270 words, roughly 8.5 to 9 minutes at a natural pace (inside the 5 to 10 minute limit). Each section below is one slide; paste the text into your voice tool slide by slide, or read it aloud while advancing. The same text is also in each slide's speaker notes.

Before recording: replace [Your Name] on slide 1. On slide 17, optionally switch to a terminal after the first sentence and run `python demo.py distributed` from the `src` folder as a short live demo (it takes a few seconds and prints internal vs. external AUROC, SHAP vs. true importance, and the grouped SHAP shares). Then come back for the closing lines.

## Slide 1: Title (~20 s)

Hi, I’m [Your Name]. My project asks one question: if a clinical AI model is cheating, will explainable AI catch it? To find out, I built a synthetic intensive care unit where I know the truth, planted problems in it on purpose, and checked whether SHAP explanations noticed.

## Slide 2: The problem (~30 s)

Why does this matter? In 2021, a sepsis model used at hundreds of US hospitals was tested at an outside hospital. It missed 67 percent of sepsis cases, yet it alerted on 18 percent of all patients. The data can be biased too: pulse oximeters over-read oxygen in Black patients, so dangerous low oxygen was missed about three times as often. These failures are quiet. The model still looks accurate on its home data.

## Slide 3: The gap (~30 s)

The usual answer is explainable AI. SHAP shows which features drive a prediction, so if a model relies on something it shouldn’t, the explanation should reveal it. The catch is that on real hospital data nobody knows the true mechanism, so nobody can grade the explanation. So I flipped the problem: build a world where the truth is known, break it on purpose, and grade the explanations.

## Slide 4: Research questions (~25 s)

I had four questions. Detection: does SHAP flag a shortcut, and does the flag predict the performance drop at a new hospital? Faithfulness: how close are the explanations to the truth? Repair: does removing what SHAP flags bring performance back? And bias: can SHAP reveal measurement and label bias, and which fix closes the gap?

## Slide 5: Approach (~30 s)

Here is the pipeline. A simulator generates ICU patients whose true risk is a known formula. I plant shortcuts or biases. I train three kinds of models at a development hospital, site A, and test them there and at site B, where the shortcut no longer works. Then I explain every model, compare the explanation with the exact truth, and test whether fixes based on the explanation help. Finally, I repeat the shortcut test on real data.

## Slide 6: The testbed (~35 s)

The key design choice is that true risk is additive in log-odds, so I get the exact true Shapley value for every patient for free. There are fifteen correlated clinical features with realistic shapes, and sex and group membership have zero true effect. I plant four failures: a STAT-order flag that leaks the outcome at the training hospital only; the same leak spread over four workflow counts; oximeters that over-read by three points in group G; and up to half of group G’s real events going unrecorded.

## Slide 7: The explainer (~30 s)

The SHAP library wasn’t available in my environment, which was the first risk. So I wrote my own Shapley estimator. It walks from a background patient to the real patient, switching one feature at a time in random order, and credits each feature with the change in output. I checked it against brute-force exact values over all 65,536 feature combinations. Agreement is about 0.96 per patient at my setting, and above 0.996 with more samples.

## Slide 8: Result 1: concentrated shortcut (~35 s)

First result. The shortcut makes the model look better at home and worse away: gradient boosting drops from 0.947 to 0.864 AUROC with the strongest shortcut, the same pattern as the sepsis model. When the shortcut is a single column, SHAP catches it early. Once it costs about two AUROC points, all fifteen models rank it first or second. And its share of attribution predicts the external drop, with a correlation of 0.94. So SHAP shows not just that the model cheats, but how much.

## Slide 9: Result 1, continued: distributed shortcut (~35 s)

Now the twist. I spread the same kind of leak across four ordinary workflow counts, like lab draws and note length. Each looks modest and blends in among the vital signs. At moderate strength, only 27 percent of models show any of them in the top five, compared with 100 percent for the single flag. Each count gets at most 9 percent of the attribution, but together they get 30 percent. Someone reading a SHAP chart feature by feature would miss it.

## Slide 10: Result 2: repair (~35 s)

Can we fix it? A top-five review fixes the single flag, but does nothing for the spread-out leak until it’s extreme. What works is grouped SHAP: sum the attributions by feature type, such as physiology or process of care, and compare each group with a null, which is the same model retrained with that group shuffled. With that threshold, the process-of-care group was flagged in every model from moderate strength, with zero false alarms, and removing it restored external AUROC to 0.908, the same as removing the true shortcut.

## Slide 11: Result 3: faithfulness (~25 s)

A subtler finding: a cheating model does not have nonsense explanations everywhere. On the clinical features, SHAP stays faithful to the truth, with a per-patient correlation between 0.84 and 0.89 at every shortcut strength. All the cheating sits in the shortcut. That’s dangerous in practice: a reviewer who only checks that the clinical explanations make sense will be reassured.

## Slide 12: Result 4: bias (~50 s)

Now the biases. With oximeter bias and under-diagnosis together, the model misses 48 percent of real deteriorations in group G, versus 28 percent for everyone else, while overall AUROC barely moves. What does SHAP show? Oximeter bias alone gives the group feature a positive attribution; under-diagnosis alone makes it negative. Together they nearly cancel, even though the harm is the largest in the study. And the model credits low oxygen in group G at less than half its true value, which I can only see because I know the truth. As for fixes: dropping the group variable made oximeter bias worse, group thresholds left the risk scores wrong by a factor of two, and only a 5 percent chart audit fixed both.

## Slide 13: Real-data check (~35 s)

To check that this isn’t a quirk of my simulator, I planted a fake scanner-site feature into the real Wisconsin breast cancer data. SHAP found it: it was in the top five in ten of ten logistic regression splits and seven of ten boosting splits. But the external drop was only half an AUROC point, because the real features are already nearly perfect. So a high-ranked shortcut is a reason to test at another site, not proof of failure.

## Slide 14: What failed (~35 s)

Since this is a high-risk project, here is what didn’t work. My oximeter correction was only partial: it estimated a 2-point offset instead of 3, because readings capped at 100 percent can’t be uncapped. My label correction overshot at 50 percent under-diagnosis, because the audit had only about 40 positive cases from group G. My first distributed design was too easy to detect, so I re-calibrated it before looking at any explanations. And single-patient estimates are a bit noisy, so the global results deserve more trust.

## Slide 15: Takeaways (~30 s)

What would I tell a hospital using SHAP? One: group attributions by feature type and compare them with a permutation null; that took detection from 27 to 100 percent. Two: large attribution on workflow features means you should test at another site before deploying. Three: SHAP is not a fairness audit; it faithfully explains biased data, and two biases can cancel in the plot. Four: budget for gold labels; a thousand reviewed charts beat every algorithm I tried.

## Slide 16: Future directions (~25 s)

If I did it again, I’d add interactions and time series from the start, stratify the gold audit by group, and pre-register my thresholds. Next steps: repeat the study on real multi-site ICU data like eICU or MIMIC, learn the feature groups automatically, and test whether clinicians can tell a cheating model from an honest one by looking at SHAP plots.

## Slide 17: Code, demo and close (~20 s)

Everything reproduces from two commands: one runs all the experiments in about seven minutes, and the other regenerates every figure. To sum up: SHAP is a good shortcut detector when you group its attributions, but it is not a fairness audit. Thank you for listening.

Total estimated length: about 8.8 minutes.