# LMMST

大模型推理服务压力测试工具。对 OpenAI 兼容接口按「输入/输出长度组合 × 并发数 × 重复轮次」发起流式压测，落盘请求级表格明细，再汇总成 Markdown 报告。

## 快速开始

```bash
pip install -r requirements.txt
```

1. 跑压测：`python StressTester.py`
2. 出报告：`python MdGenerator.py`（默认 `is_report=True`，输出 3 项核心指标；完整 7 项指标见下方命令行参数）

不传参数时，两步均使用代码中的默认参数（`target=test`、`model_abbr=Q2.5Ins0.5B`、`test_times=2`、并发 `50/100/150/200/250`）。

## 命令行参数

输入`python StressTester.py --help` / `python MdGenerator.py --help` 可查看帮助。参数名沿用代码中原有的变量名。

`StressTester.py`：

| 参数 | 默认值 | 说明 |
|:---|:---|:---|
| `--target` | `test` | 目标配置，对应 `configs/envs/{target}.env` |
| `--model_abbr` | `Q2.5Ins0.5B` | 模型缩写，需与 `results/outputs` 下的目录名一致 |
| `--test_times` | `2` | 重复压测轮次 |
| `--concurrencies` | `50 100 150 200 250` | 并发数列表，空格分隔（`nargs='+'`） |

`MdGenerator.py`：

| 参数 | 默认值 | 说明 |
|:---|:---|:---|
| `--target` | `test` | 同上 |
| `--model_abbr` | `Q2.5Ins0.5B` | 同上 |
| `--test_times` | `2` | 汇总最近 N 次压测结果 |
| `--is_report` | `True` | `True` 输出 3 项核心指标；`False` 输出 7 项完整指标（传字符串 `True`/`False`） |
| `--run_stress` | `False` | 出现即先跑压测再出报告；默认仅用已有结果出报告 |
| `--concurrencies` | `50 100 150 200 250` | 并发数列表，需与压测端一致，否则找不到对应结果文件 |

示例：

```bash
python StressTester.py --target test --model_abbr Q2.5Ins0.5B --test_times 2 --concurrencies 50 100 150
python MdGenerator.py --target test --model_abbr Q2.5Ins0.5B --test_times 2 --is_report False
python MdGenerator.py --target test --run_stress
python StressTester.py --help
```

## 目录结构

```
LMMST/
├── README.md
├── requirements.txt
├── StressTester.py          # 压测入口，生成 xlsx 明细
├── MdGenerator.py           # 汇总 xlsx 生成 Markdown 报告
├── configs/
│   ├── envs/
│   │   └── test.env         # vLLM 服务地址（本地 IP）、模型名、分词器路径
│   └── json/
│       ├── test_type.json   # 测试类型：展示名 + 输出 token 上限
│       └── prompts.json     # 与 test_type.json 同 key 对应的压测专用提示词
├── tf_caches/
│   └── tokenizers/
│       └── deepseek-ai/DeepSeek-V3.1/   # 本地分词器（默认 DeepSeek-V3.1）
└── results/
    ├── outputs/             # 请求级 xlsx 明细
    └── mdfiles/
        ├── template.md      # 报告头部模板
        └── {月}月/{月}-{日}/压力测试-*.md   # 生成的报告
```

## 配置文件示例

`configs/json/` 下两个文件均为压测用途配置（提示词仅用于保证输入/输出长度，可自行修改），示例：

`test_type.json`（定义测试类型、展示名与最大输出 token）：

```json
    "short_in_short_out": {
        "log": "短输入短输出",
        "max_tokens_num": 20
    },
```

`prompts.json`（与上述 key 对应的压测提示词）：

```json
    "short_in_short_out": [
        "法国的首都是哪里？请简要描述该城市的特点。"
    ],
```

## 输出路径

- 明细：`results/outputs/{target}/{model_abbr}/{日期}/{测试类型}/第N次/{并发}并发_{时间戳}.xlsx`
    （第 1 行元信息、第 2 行列名、第 3 行起明细，冻结首两行）
- 报告：`results/mdfiles/{月}月/{月}-{日}/压力测试-{target}-{model_abbr}_{日期}-{N}次测试结果汇总_{时间戳}.md`

## 指标口径

最终输出的 md 文件按指标范围分为两种，共用同一份 xlsx 明细，仅报告表格的指标行数不同：

| 版本 | 参数 | 表格指标行 |
|:---|:---|:---|
| 最终输出版（默认） | `--is_report True` | 3 行：请求成功率、端到端延迟（平均/p95/p99）、首Token时间（平均/p95/p99） |
| 完整指标版 | `--is_report False` | 在 3 行核心指标基础上追加 4 行：平均每秒token数（平均/最小）、单token生成时间(ms)、输出Token数(Tokens)、吞吐量(Req/s)，共 7 行 |

两种版本均按测试类型分节，表格列为各并发数；单元格为多次压测结果的取值范围（如 `平均：310ms-336ms`）或单值。

每次正式压测前会先用 2 并发预热（只打印到终端但不落盘），默认并发 50/100/150/200/250。

## 注意

- 如果 `./configs/json/prompts.json` 缺少 `./configs/json/test_type.json` 中的 key 会抛 `KeyError`，需保持一致。
