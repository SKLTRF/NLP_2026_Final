# The Effect of Emotional Rewriting on LLM-based Fake News Judgment

This National Taiwan University NLP final project tests whether emotional wording changes how LLMs judge Chinese claims. We compare rule-based and LLM-based rewrites of CANDY and Cofacts claims, using Qwen2.5-7B-Instruct and Llama-3.3-70B-Instruct as judges.

## Main finding

LLM-based rewriting changed the judges' true/fake labels more often than rule-based rewriting. The paper reports these average flip rates relative to the neutral version:

| Rewriting method | Average flip rate |
| --- | ---: |
| LLM-based | 41.64% |
| Rule-based | 17.89% |

## Project files

- [Paper (PDF)](The%20Effect%20of%20Emotional%20Rewriting%20on%20LLM-based%20Fake%20News%20Judgment.pdf)
- [Experiment code](codes/)
- [Experiment setup and results guide](result/README_overall.md)
- [Summary workbook](result/result.xlsx) and [supporting outputs](result/)
