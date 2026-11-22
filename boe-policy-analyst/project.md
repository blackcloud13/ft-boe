[x] 1. Obtain 3 MPC reports
   Select tightening, stable and easing periods; download statements and minutes.
   Deliverable: 3 source documents

[] 2. Review reports and refine questions
   Read the reports, refine the question bank and identify what a good answer looks like.
   Deliverable: Agreed question set

[] 3. Technical setup — fully offline capable
   Choose base model; install Python, MLX/LoRA tooling and dependencies; download model weights; verify offline inference and training.
   Deliverable: Working local environment

[] 4. Design fine-tuning approach
   Define input/output schema, labelling rules, training examples, data splits and evaluation metrics.
   Deliverable: Training and evaluation specification

[] 5. Execute first fine-tuning pass
   Prepare a small labelled dataset, establish baseline performance, run LoRA fine-tuning and compare results.
   Deliverable: First trained adapter + results

[] 6. Expand the training dataset
   Collect historical MPC communications, automate extraction, clean and label additional examples.
   Deliverable: Larger validated dataset

[] 7. Train and evaluate V1
   Fine-tune on the expanded dataset; test on unseen meetings; measure accuracy, evidence quality and consistency.
   Deliverable: Evaluated BoE specialist model

[] 8. Improve and package
   Experiment with hyperparameters and prompts; save reproducible scripts, model adapter and documentation.
   Deliverable: Reusable offline project

[] 9. Extend into forecasting — V2
   Introduce historical economic data, future MPC decisions and eventually market outcomes.
   Deliverable: Next research project