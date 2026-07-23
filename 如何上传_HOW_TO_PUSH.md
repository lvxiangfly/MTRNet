# 如何发布（方式三：代码上 GitHub，数据/模型上 Figshare）

按你的选择，大文件（数据+模型）放 Figshare 拿 DOI，本 GitHub 仓库只放代码/配置/结果（仅 4.2 MB，轻量、无需 LFS）。

## 步骤 1：把数据/模型上传到 Figshare，拿 DOI
1. 打开 https://figshare.com ，登录（可用 GitHub/ORCID 账号）
2. 点 **New upload**
3. 拖入 `d:\科研工作\PLos One\小修\mtrnet_data_model_Figshare.zip`
4. 填元数据：
   - Title：MTRNet — Rice Disease Dataset, OOD Images, and Trained Model
   - Authors：与论文一致
   - Description：简述内容（阳性 5932 图 + 1000 OOD 图 + 训练模型）
   - License：建议 CC-BY-4.0
   - 关联：可填论文标题
5. 点 **Publish** → 得到一个 **DOI**（Figshare 形如 `10.6084/m9.figshare.XXXXXXX`）

## 步骤 2：把本文件夹推送到 GitHub
```bash
cd "d:/科研工作/PLos One/小修/GitHub仓库"
git init
git add .
git commit -m "MTRNet: code, configs, seeds, results (data/model on Figshare)"
git branch -M main
git remote add origin https://github.com/<你的用户名>/<仓库名>.git
git push -u origin main
```
（仅 4.2 MB，普通推送即可，无需 Git LFS。）

## 步骤 3：回填链接（3 处）
把两个真实地址填进去：

| 占位符 | 替换为 | 出现位置 |
|--------|--------|---------|
| `[GitHub repository URL]` | 你的 GitHub 仓库地址 | 论文 Data Availability、Response 第3点、本仓库 README、Figshare 描述 |
| `[Figshare DOI]` | 你的 Figshare DOI | 论文 Data Availability、Response 第3点、本仓库 README/data/models 说明 |

搜索并替换：
- `Manuscript.docx` 与 track 版：搜 `[GitHub repository URL]` 和 `[Figshare DOI]`
- `Response to Reviewers.docx`：同上
- 本仓库 `README.md`、`data/README_DATA.md`、`models/README_MODEL.md`

## 完成后
GitHub（代码可复现）+ Figshare（数据/模型 DOI）双链接，完全满足 PLOS 数据开放政策与审稿人 #3 第 3 点。
