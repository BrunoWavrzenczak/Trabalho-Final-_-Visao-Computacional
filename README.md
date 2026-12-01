# Trabalho Final — Detecção e Segmentação de Animais Camuflados com Múltiplas Arquiteturas

**Disciplina:** CI1026 - Visão Computacional e Percepção  
**Autores:** Bruno Wavrzenczak, Edison Luiz Matias Junior (GRR20211790) e Efi Fuchs Santos da Silva (GRR20211775)

Este repositório contém o estudo comparativo experimental entre **6 arquiteturas distintas** (3 especialistas em *Camouflaged Object Detection* e 3 generalistas) aplicadas à segmentação de animais camuflados, avaliando métricas quantitativas em **100 imagens do COD10K** (*IoU*, *Dice*, tempo médio e taxa de detecção) e inspeção visual em **8 amostras de dificuldade extrema** em *Apple Silicon (MPS)*.

---

## Modelos Avaliados (COD10K-100 em MPS)

| Modelo | Arquitetura | Treino / Paradigma | Tempo Médio | IoU Médio | Dice Médio | Detecções |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **BiRefNet-COD** | Swin-L + Bilateral Reference | Especialista COD (COD10K) | 1,927 s | **0,8221** | **0,8917** | 100/100 |
| **CamoDiffusion** | PVT-v2-B4 + DDPM (10 passos) | Especialista COD (COD10K) | 0,838 s | 0,7709 | 0,8526 | 100/100 |
| **SINet-V2** | CNN Res2Net-50 + NCD/GRA | Especialista COD (COD10K) | **0,028 s** | 0,6674 | 0,7728 | 100/100 |
| **RMBG-1.4 / IS-Net** | CNN RSU / U²-Net | Generalista Saliente | 0,183 s | 0,3551 | 0,4477 | 100/100 |
| **VMamba-S** | VSSM + UPerNet | Generalista Semântico (ADE20K) | 1,271 s | 0,0869 | 0,1229 | 49/100 |
| **SAM 2.1** | Hiera ViT (*mask-generation*) | Foundation Model *Zero-Shot* | 12,080 s | 0,0650 | 0,0684 | 89/100 |

---

## Estrutura do Projeto

- `01_extract_samples.py`: Extrai amostras desafiadoras do *shard* de teste do COD10K (`data/cod10k_test_0.parquet`) via contraste local CIELAB.
- `common_eval.py`: Módulo compartilhado para inferência, binarização/limpeza de máscaras, renderização (sem *bounding boxes*), cálculo de métricas e exportação de CSV.
- `02_run_birefnet_cod.py`: Inferência com `ZhengPeng7/BiRefNet-COD` → `output/birefnet_cod/`.
- `03_run_sinet_v2.py`: Inferência com `SINet-V2` → `output/sinet_v2/`.
- `04_run_camodiffusion.py`: Inferência com `CamoDiffusion` → `output/camodiffusion/`.
- `05_run_sam2.py`: Inferência com `facebook/sam2.1-hiera-small` → `output/sam2/`.
- `06_run_rmbg_isnet.py`: Inferência com `briaai/RMBG-1.4` → `output/rmbg_isnet/`.
- `07_run_vmamba_s.py`: Inferência com `VMamba-S` (UPerNet ADE20K, filtro *animal/person*) → `output/vmamba_s/`.
- `08_build_comparison_panels.py`: Gera os painéis comparativos `2×4` em `output/panels/` e a tabela consolidada das 8 amostras em `output/summary_6models.csv`.
- `09_eval_cod10k_100.py`: Avalia os 6 modelos em 100 imagens determinísticas do COD10K (`seed=42`) → `output/cod10k_100/` e `output/cod10k_100_summary.csv`.
- `relatorio_viabilidade.qmd` / `relatorio_viabilidade.pdf`: Relatório técnico completo (Introdução, Metodologia, Resultados e Conclusão).

---

## Execução

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Executar cada modelo individualmente nas 8 amostras visuais
python 02_run_birefnet_cod.py
python 03_run_sinet_v2.py
python 04_run_camodiffusion.py
python 05_run_sam2.py
python 06_run_rmbg_isnet.py
python 07_run_vmamba_s.py

# Gerar painéis comparativos
python 08_build_comparison_panels.py

# Avaliar métricas quantitativas em 100 imagens do COD10K
python 09_eval_cod10k_100.py
```

Para recompilar o relatório PDF via `pandoc` + `xelatex`:

```bash
pandoc relatorio_viabilidade.qmd -f markdown -o relatorio_viabilidade.pdf --pdf-engine=xelatex -V geometry:top=16mm -V geometry:bottom=18mm -V geometry:left=16mm -V geometry:right=16mm -V colorlinks=true -V toc=true -V toc-title="Sumário" -V numbersections=true
```
