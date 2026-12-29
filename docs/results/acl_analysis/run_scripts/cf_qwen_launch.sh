#!/bin/bash
# run on node1: 10 runs, two per GPU on GPUs 2-6. Flip seed = training seed - 1, shared by IT, Sym and Flip.
R=/home/aneeraj/training/symbol_training/cf_qwen_run.sh
go() { setsid nohup bash $R "$@" >/dev/null 2>&1 < /dev/null & sleep 8; }
go 2 cf_qa_base    0 base
go 3 cf_qa_IT_s1   0 2026-08-23/004932_qa_h-cr-m14en_nosym/lora_epoch3_periodic.pt
go 4 cf_qa_IT_s2   1 2026-08-23/005022_qa_h-cr-m14en_nosym/lora_epoch4_periodic.pt
go 5 cf_qa_IT_s3   2 2026-08-28/235131_qa_h-cr-m14en_nosym/lora_epoch3_periodic.pt
go 6 cf_qa_Sym_s1  0 2026-08-23/003002_qa_h-cr-m14en_dpi_ha/lora_epoch3_periodic.pt
go 2 cf_qa_Sym_s2  1 2026-08-23/003016_qa_h-cr-m14en_dpi_ha/lora_epoch2_periodic.pt
go 3 cf_qa_Sym_s3  2 2026-08-23/003227_qa_h-cr-m14en_dpi_ha/lora_epoch3_periodic.pt
go 4 cf_qa_Flip_s1 0 2026-09-03/014617_qa_h-cr-m14en_nosym_swap_per_instance/lora_epoch2_periodic.pt
go 5 cf_qa_Flip_s2 1 2026-09-03/014636_qa_h-cr-m14en_nosym_swap_per_instance/lora_epoch3_periodic.pt
go 6 cf_qa_Flip_s3 2 2026-09-03/014804_qa_h-cr-m14en_nosym_swap_per_instance/lora_epoch4_periodic.pt
