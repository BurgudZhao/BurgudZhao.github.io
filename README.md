# 布日古德 · 个人主页（GitHub Pages 上传文件）

夜景草原主题的静态个人网站。本文件夹内的文件请**全部上传**到仓库根目录，`index.html` 必须位于仓库根目录。

## 上传步骤

1. 打开 GitHub，新建一个公开仓库，名称填：`BurgudZhao.github.io`
   - 保持为空仓库，**不要**勾选 README / license / .gitignore
2. 进入新仓库，点 **Add file → Upload files**
3. 把本文件夹里的**全部文件和子文件夹**（418 个文件，含隐藏的 `.nojekyll`）拖进上传框
4. 点 **Commit changes** 提交
5. 进入仓库 **Settings → Pages**，Source 选择 **Deploy from a branch**，分支选 `main`、目录选 `/ (root)`，保存
6. 等待 1–2 分钟后打开 `https://burgudzhao.github.io/`

> 网页上传约 379 MB（418 个文件），建议网络稳定时操作；如中途失败，用下方本地命令重试更可靠。

### 备选：本地 git 推送

在本文件夹（已去掉 `.git`）打开终端执行：

```powershell
git init -b main
git add .
git commit -m "Deploy personal site"
git remote add origin https://github.com/BurgudZhao/BurgudZhao.github.io.git
git push -u origin main
```

## 站点内容

| 路径 | 说明 |
|---|---|
| `index.html` | 主页：个人信息、日常区（时钟/天气/日历/文章）、功能区 |
| `about.html` | 个人简介 |
| `license.html` | MIT 协议页面 |
| `form_decoder_v3p/` | 蒙古文形态解码模型介绍页、离线包 `form_decoder_v3p.zip`、可离线运行源码 |
| `蒙古语语音教程/` | 蒙古语语音教程学习页与课程音视频 |
| `assets/me.jpg` | 个人照片（本地资源，不请求外部地址） |

所有站内链接与资源引用均为**相对路径**，放在仓库根目录或子目录都能正常打开；已逐一核对，无失效引用。

## 体积说明

站点约 379 MB：教程音视频约 320 MB、模型离线包与权重约 59 MB。GitHub 单文件上限 100 MB，当前最大文件 `best.pt` 约 30 MB，符合要求。

## 协议

本项目以 [MIT License](LICENSE) 开源，Copyright © 2026 布日古德。
