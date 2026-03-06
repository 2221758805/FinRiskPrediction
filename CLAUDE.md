# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.


## 项目概述

这是一个阿里云天池学习赛项目：**金融守护者 - 金融风险预测学习赛**。任务是根据贷款申请人的信息预测其违约可能性，属于二分类问题。

## 数据说明

数据文件位于 `data/` 目录：

| 文件 | 大小 | 说明 |
|------|------|------|
| `train.csv` | 166MB | 训练集，约80万条 |
| `testA.csv` | 41MB | 测试集A，约20万条 |
| `sample_submit.csv` | 2MB | 提交样例 |

### 数据特征
训练集包含47列变量：
- 业务特征：贷款金额(loanAmnt)、期限(term)、利率(interestRate)、贷款等级(grade/subGrade)、年收入(annualIncome)、债务收入比(dti)、fico信用分数范围(ficoRangeLow/High)等
- 匿名特征：n0-n14（共15个）
- 目标变量：`isDefault`（1表示违约，0表示未违约）

### 评测标准
ROC-AUC（越大越好）

### 提交格式
```csv
id,isDefault
800000,0.5
800001,0.5
...
```
