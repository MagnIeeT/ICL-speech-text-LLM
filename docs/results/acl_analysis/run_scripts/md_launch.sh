#!/bin/bash
# run on node1: missing-definition test, 18 jobs = 30 passes, two at a time per GPU on GPUs 2-6, about 3 passes per slot
R=/home/aneeraj/training/symbol_training/md_run.sh
go() { setsid nohup bash $R "$@" >/dev/null 2>&1 < /dev/null & sleep 6; }
S=nosym_swap_per_instance
go 2 md_qa_Sym_s1 qwen 2026-08-23/003002_qa_h-cr-m14en_dpi_ha/lora_epoch3_periodic.pt
go 3 md_af_Sym_s1 flamingo 2026-08-02/112859_af_h-cr-m14en_dpi_ha/lora_epoch4_periodic.pt
go 4 md_qa_Sym_s2 qwen 2026-08-23/003016_qa_h-cr-m14en_dpi_ha/lora_epoch2_periodic.pt
go 5 md_af_Sym_s2 flamingo 2026-08-02/112912_af_h-cr-m14en_dpi_ha/lora_epoch5_final.pt
go 6 md_qa_Sym_s3 qwen 2026-08-23/003227_qa_h-cr-m14en_dpi_ha/lora_epoch3_periodic.pt
go 6 md_af_Sym_s3 flamingo 2026-08-02/113131_af_h-cr-m14en_dpi_ha/lora_epoch1_periodic.pt
go 2 md_qa_IT_s1 qwen 2026-08-23/004932_qa_h-cr-m14en_nosym/lora_epoch3_periodic.pt md_qa_Flip_s1 qwen 2026-09-03/014617_qa_h-cr-m14en_$S/lora_epoch2_periodic.pt md_af_IT_s1 flamingo 2026-08-02/112544_af_h-cr-m14en_nosym/lora_epoch4_periodic.pt
go 3 md_qa_IT_s2 qwen 2026-08-23/005022_qa_h-cr-m14en_nosym/lora_epoch4_periodic.pt md_qa_Flip_s2 qwen 2026-09-03/014636_qa_h-cr-m14en_$S/lora_epoch3_periodic.pt md_af_IT_s2 flamingo 2026-08-02/112555_af_h-cr-m14en_nosym/lora_epoch5_final.pt
go 4 md_qa_IT_s3 qwen 2026-08-28/235131_qa_h-cr-m14en_nosym/lora_epoch3_periodic.pt md_qa_Flip_s3 qwen 2026-09-03/014804_qa_h-cr-m14en_$S/lora_epoch4_periodic.pt md_af_IT_s3 flamingo 2026-08-28/235526_af_h-cr-m14en_nosym/lora_epoch5_final.pt
go 5 md_af_Flip_s1 flamingo 2026-08-29/003509_af_h-cr-m14en_$S/lora_epoch2_periodic.pt md_af_Flip_s2 flamingo 2026-08-29/003524_af_h-cr-m14en_$S/lora_epoch4_periodic.pt md_af_Flip_s3 flamingo 2026-08-29/003530_af_h-cr-m14en_$S/lora_epoch3_periodic.pt
