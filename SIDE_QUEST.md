# Side quest: do open-vocabulary detectors find the wrapped pallets?

I didn't stop at a plan: I ran it on public warehouse images (LOCO, TU Munich). I used
200 images from one warehouse as the "pallet station", 64 wrapped pallets among 654,
and six models. Code, data and figures: **https://github.com/g00dAA/open-vocab-pallet-eval**

## The evening

1. **Fix the question before running anything.** "Detects all pallets" has to become a
   number: the share of pallets found at a fixed false-alarm budget (1 per image), shown
   separately for wrapped and unwrapped pallets. Also decide up front which pallets count
   (I used close ones, ≥15% of image width) and what a correct box is (the wooden base,
   or base plus load).
2. **Label what's missing.** The boxes exist; the wrapped/unwrapped tag doesn't. Tag each
   pallet from crops that include the load above it, and mark unclear ones as unclear
   instead of guessing. This is the slowest step.
3. **Run several models and keep every box (about 45 minutes on a laptop GPU).** OWLv2,
   Grounding DINO tiny and base, YOLO-World, YOLOE, and OWLv2 with 3 example crops
   instead of text, each with 6 prompts from `pallet` to `stretch-wrapped pallet`. I
   saved every box down to a score of 0.01, so any threshold can be evaluated afterwards
   without re-running the models.
4. **Evaluate, then look at the pictures.** Recall-versus-false-alarm curves per group,
   a bootstrap CI on the wrapped numbers, a gallery of every wrapped pallet (found or
   missed), and a hand check of the top false alarms.

## What I'd show the team next morning

- **One chart:** pallets found versus false alarms, wrapped vs unwrapped, one panel per
  model.
- **Answer: no model finds all of them out of the box.** The best one, OWLv2, finds 53% of
  wrapped and 34% of unwrapped pallets at 1 false alarm per image.
- **The stretch film isn't the problem; racks and stacks are.** On the floor, wrapped
  pallets are found as often as unwrapped ones (OWLv2: 71% vs 63%). On racks and in stacks
  every model collapses, wrapped or not (OWLv2: 18% vs 19%).
- **The fast models don't know "pallet".** YOLO-World (35 ms) finds 4%. YOLOE does better,
  but it never finds more than 42% of wrapped pallets at any threshold. The slower models
  (0.6–0.9 s per image) see 88–92% of wrapped pallets if you accept every box: the
  problem is confidence, not visibility.
- **Two-thirds of the top "false alarms" are a labelling question.** Of the 48
  highest-scoring false alarms, 31 are on real pallets: boxed differently from the label,
  boxed twice, boxed as a whole stack, or unlabelled. We should agree on the box
  convention before tuning anything.
- **Proposal:** use OWLv2 as an auto-labeler. At about 10 false boxes per image it
  pre-draws about 80% of pallets, and a person deletes the wrong ones. Then fine-tune a
  fast detector on our own station images, with the labelling effort on racks and stacks.
- **Caveat stated up front:** 64 wrapped pallets gives a ±15-point confidence interval.
  This is a go/no-go signal, not a benchmark.
