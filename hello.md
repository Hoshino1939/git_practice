# Git 学习笔记

**我现在在哪个分支？这次提交会保存什么？GitHub 上能看到吗？** 打开 VS Code 以后，先用下面几条命令回答这三个问题。本文的命令在 `git_practice` 根目录的 PowerShell 中执行。各节是独立场景，不需要从头到尾运行。

```powershell
git rev-parse --show-toplevel
git status -sb
git diff --cached
git branch -vv
```

第一条命令输出的路径应以 `git_practice` 结尾。第二行显示当前分支和文件状态。第三行显示已经选入下一次提交的改动。第四行显示各本地分支及其上游。**本地记录的远程状态可能过时**，联网执行 `git fetch origin` 后再判断是否已同步。

| 我想查什么 | 跳转 |
| --- | --- |
| 建仓、目录、忽略文件 | [仓库与文件](#repo) |
| 为什么保存了却没提交？ | [工作区与暂存区](#staging) |
| 短哈希、查看旧版、找回改名前的笔记 | [提交与历史](#history) |
| 创建分支、比较版本、审核后合并 | [分支与审核](#branches) |
| 为什么有时是一条直线，有时能看见分叉？ | [两次真实合并](#merges) |
| 写错了怎样撤销？ | [撤销与回退](#undo) |
| 连接远程、拉取、推送和处理冲突 | [GitHub 与协作](#remote) |
| 提交一直等待、图看不到、推送失败 | [VS Code 排查](#vscode) |
| 想亲自验证结果 | [只读练习](#quiz) |

<a id="repo" name="repo"></a>

## 仓库与文件

Git 在本地保存版本历史。GitHub 托管远程仓库。断网时仍可以查看已有历史、创建分支、提交和合并。把提交发到 GitHub 才需要网络和相应权限。

毕业设计主项目和 `git_practice` 是两个独立仓库。外层忽略了练习目录。在外层执行 `git status` 看不到练习笔记的改动，进入练习目录后再执行就能看到。也可以在外层执行 `git -C git_practice status`。

| 路径 | 在练习中的用途 |
| --- | --- |
| `.git/` | 保存对象、分支引用、暂存区和仓库配置。日常用 Git 命令操作 |
| [README.md](README.md) | 练习目标和仓库入口 |
| [fruits.txt](fruits.txt) | 用“牛奶被分进水果”练习追踪错误提交 |
| `hello.md`、`hello_picture/` | 这份笔记及其配图。图片使用相对路径，随笔记一起提交 |
| `.gitignore` | 指定哪些未跟踪文件可以忽略，例如 `.env`、`node_modules/` |

### 从哪里开始

- **新建本地仓库**。在新项目目录执行 `git init -b main`，创建初始分支。保存首个文件后，执行 `git add -- README.md` 和 `git commit -m "初始化练习仓库"`。
- **下载已有仓库**。在准备存放项目的父目录执行 `git clone 仓库地址`。把“仓库地址”替换为 GitHub 上复制的 URL。克隆通常自动创建名为 `origin` 的远程。
- **已有本地仓库**。直接进入目录。用 `git config --get user.name` 和 `git config --get user.email` 核对提交署名。署名和 GitHub 登录认证分开管理。

### 为什么没有看到 .env 和 node_modules

`.gitignore` 中的 `#` 表示注释。练习文件第一行曾用 `//` 写说明，Git 会把它当作一条匹配规则。正确写法如下。

```gitignore
# 本地环境变量和依赖目录
.env
node_modules/
```

用 `git check-ignore -v -- .env node_modules/test` 查看命中的规则和行号。Git 不单独保存空目录，`hello_picture/` 需要有已跟踪的图片，克隆后才能随仓库出现。

已经提交过的文件仍会被跟踪。确实要保留本地文件并停止跟踪时，才用 `git rm --cached -- 文件名`，检查暂存区后提交。若密钥曾经上传，还需要立即撤销或轮换密钥，后续忽略文件无法清除旧历史中的内容。

<a id="staging" name="staging"></a>

## 工作区与暂存区

假设上次提交的笔记只有标题，记为 A。补完第一段并执行 `git add hello.md`，这一版叫 B。又补了一张表并保存，得到 C。现在直接运行 `git commit -m "补充第一段"`，表格会进入提交吗？

![工作区为 C，暂存区为 B，HEAD 为 A。git diff 比较 C 和 B，git diff --cached 比较 B 和 A。](hello_picture/staging.png)

**提交的是 B，表格仍留在工作区。** `git add` 会把执行当时的内容放入暂存区。后面又改了文件，想把新改动一起提交就要再次暂存。

| 命令 | 比较对象 | 能回答的问题 |
| --- | --- | --- |
| `git status --short` | 文件状态概览 | 新增、修改、删除了哪些文件？ |
| `git diff` | 工作区与暂存区 | 哪些已跟踪的改动还没选中？ |
| `git diff --cached` | 暂存区与当前提交 | 普通 `git commit` 将保存哪些改动？ |
| `git diff HEAD` | 工作区与当前提交 | 暂存和未暂存的改动合在一起是什么？ |
| `git diff --cached --stat` | 暂存区与当前提交 | 准备提交的文件数量和改动规模多大？ |

新文件显示为 `??` 时，普通 `git diff` 通常不会列出它的正文。先确认路径，再用 `git add -- 文件名` 和 `git diff --cached` 检查。路径前的 `--` 用来把路径和选项、版本名分开。

### 看懂状态的两列

`git status --short` 在普通状态下，第一列是暂存区相对上次提交的变化，第二列是工作区相对暂存区的变化。下表用“空”表示空格。

| 第一列 | 第二列 | 怎样理解 |
| --- | --- | --- |
| ? | ? | 新文件，尚未跟踪 |
| 空 | M | 修改了，尚未暂存 |
| M | 空 | 修改已暂存，之后没有再改 |
| M | M | 已暂存，随后又修改了同一个文件 |
| A | 空 | 新文件已暂存 |
| 空 | D | 工作区删除了文件，还没暂存删除 |
| R | 空 | 暂存后的内容被 Git 识别为重命名 |
| U | U | 合并时双方都修改了同一文件，冲突待解决 |

**本次改名就是一个例子。** 把 `hello.txt` 改为 `hello.md` 后，最初看到旧文件被删除、新文件未跟踪。将新旧两个路径一起暂存后，`git diff --cached --name-status` 显示 `R100`，说明内容完全相同。我们把纯改名作为提交 `3e921ba` 保存，再整理正文。用 `git log --follow --oneline -- hello.md` 可以沿着改名继续查看旧笔记的历史。

<a id="history" name="history"></a>

## 提交与历史

每个提交记录当时的文件快照、父提交、作者、时间和说明等信息。即便文件内容相同，父提交或其他信息不同，也可以产生不同的提交 ID。

### 真实案例：谁把牛奶加进了水果清单？

```powershell
git log --oneline -- fruits.txt
git show e9802fe -- fruits.txt
git show "e9802fe^:fruits.txt"
git show "e9802fe:fruits.txt"
```

前两条查修改记录和具体差异。后两条直接读取修改前后的文件内容，不会覆盖正在编辑的文件。修改前只有橘子、香蕉，修改后多了一行牛奶。

| 写法 | 含义 |
| --- | --- |
| `e9802fee0c39fe8513e71e0154875cca99be90aa` | 这次提交在本仓库中的完整 ID |
| `e9802fe` | 可以唯一定位它的短前缀。遇到重名就多写几位 |
| `HEAD` | 通常指向当前检出的分支，进而指向该分支最新提交 |
| `HEAD~2` | 从当前提交沿第一父提交向前走两步 |
| `4556845^1`、`4556845^2` | 同一个合并提交的第一个、第二个父提交 |

用 `git rev-parse e9802fe` 可查完整 ID。请别人帮忙检查时，可以给出仓库名、提交 ID、文件路径和目标操作。例如“对比 `e9802fe` 和它的父提交，只说明 `fruits.txt` 改了什么”。这样能区分查看、恢复文件和撤销整个提交。

<a id="branches" name="branches"></a>

## 分支与审核

分支是一个可以移动的名字。新建分支时，两个名字可以先指向同一个提交。在工作分支提交后，工作分支向前移动，`main` 仍留在原处。未提交的改动有时会跟着你切换分支，所以切换前先看 `git status`。

### 第一步：从 main 开始一项新任务

下面用下一次补充笔记举例。先确认工作区干净、所在仓库正确，分支名尚未占用。

```powershell
git status -sb
git switch main
git switch -c docs/git-review
git branch -vv
```

`git branch 分支名` 只创建分支。`git switch 分支名` 切换到已有分支。`git switch -c 分支名` 把两步合起来。练习中使用过 `fix/` 表示修复、`docs/` 表示文档、`practice/` 表示练习，这些前缀只是命名习惯。

### 第二步：修改、暂存、提交

在 VS Code 中编辑并保存 `hello.md` 后，逐项检查。

```powershell
git diff -- hello.md
git add -- hello.md
git diff --cached --stat
git diff --cached
git diff --cached --check
git commit -m "补充 Git 复习题与验证方法"
git status -sb
```

新增配图时，提交前也要暂存图片。`git add .` 会把当前目录范围内的多种改动一起暂存，可能包括无关删除。只想提交笔记时，明确写出路径更容易检查。`--check` 能检查部分空白问题，图片是否存在仍需单独预览。

### 第三步：先看完整分支，再决定是否合并

```powershell
git log --oneline main..HEAD
git diff --stat main...HEAD
git diff main...HEAD
```

`git log main..HEAD` 列出当前分支有、`main` 还没有的提交。`git diff main...HEAD` 从共同祖先比较到当前版本，适合看这项任务带来了哪些变化。即使工作区干净，这里也可能有很多改动。

**本仓库的约定**是工作分支只留在本地。先在 VS Code 中检查内容，确认对应版本无误后再合入 `main`。如果审核后又追加了提交，需要核对新增内容。

### 第四步：确认后合并

以下命令对应上面假设的 `docs/git-review` 分支。只有确认该分支内容后才执行。合并前先核对远程是否有新提交，方法见 [GitHub 与协作](#remote)。

```powershell
git switch main
git merge --no-ff docs/git-review -m "合并 Git 复习笔记"
git log --graph --oneline --decorate --all -10
git status -sb
```

`git merge` 把指定分支的历史合入**当前分支**。所以先切到 `main`。如果发生冲突，停下来对照双方内容，由本人决定取舍。合并成功后由本人推送。合并不会自动删除工作分支。希望保留分支名就保留，需要清理时先用 `git branch --merged main` 确认，再用 `git branch -d 分支名` 删除已合并的本地分支。

<a id="merges" name="merges"></a>

## 两次真实合并

**为什么创建了分支，VS Code 里仍然只有一条直线？** 图上的点代表提交，连线代表父子关系。分支名是指向提交的标签。要判断发生了什么，先看一个点有几个父提交。

![左图是从 3917459 到 002d38c 的快进合并。右图是原 main 与练习分支通过 4556845 汇合。](hello_picture/merge-history.png)

### 第一次：改了文件，图却是一条直线

`main` 原本指向 `3917459`。先在 `fix/github-cnn-symbols` 上提交符号修复 `7a234a7`，再从这个版本创建 `docs/activation-comparison`，提交激活函数笔记 `002d38c`。这两条工作分支是前后承接的关系。

期间 `main` 没有独立的新提交，而且 `002d38c` 已包含前两次提交。执行快进合并时，Git 只需把 `main` 从 `3917459` 移到 `002d38c`。两次修改都保留了，历史中没有额外的合并节点。

### 第二次：没改文件，图却出现分叉

从 `002d38c` 创建 `practice/non-ff-merge`，用 `git commit --allow-empty -m "练习：为非快进合并创建一次空提交"` 得到 `74a9c34`。确认后切回 `main`，用 `--no-ff` 合并，得到 `4556845`。

```powershell
git log --graph --oneline --decorate -4 4556845
git show -s --format="%h %p %s" 4556845
git diff --stat 002d38c 4556845
```

第二条命令会列出两个父提交。第一个 `002d38c` 是合并前的主线，第二个 `74a9c34` 是练习分支的末端。第三条命令没有输出，因为这次只改变了提交关系，文件内容完全一致。

| 合并方式 | 可以快进时 | 双方各有新提交时 |
| --- | --- | --- |
| `git merge --ff 分支名` | 移动当前分支指针 | 尝试创建合并提交，可能冲突 |
| `git merge --ff-only 分支名` | 移动当前分支指针 | 停止，留给人判断 |
| `git merge --no-ff 分支名` | 仍创建合并提交 | 尝试创建合并提交，可能冲突 |

如果工作分支的提交已经全部包含在当前分支时，再执行 `--no-ff` 也不会凭空补出一个合并节点。想查看主线每次接收了哪些任务，可以使用 `git log --first-parent --oneline main`。

**当前选择**是在 `main` 接收审核通过的任务时使用 `--no-ff`。练习仓库已经设置 `git config --local branch.main.mergeOptions --no-ff`。用 `git config --show-origin --get branch.main.mergeOptions` 检查来源和取值。它保存在本机的 `.git/config`，不会随笔记推送给其他人。在新电脑上仍可显式写出 `--no-ff`。

<a id="undo" name="undo"></a>

## 撤销与回退

先问自己两件事。**改动是否已经提交？是否已经有人拿到这个提交？** 撤销的范围不同，选择的命令也不同。以下为互相独立的例子。

| 当前情况 | 对应操作 | 结果 |
| --- | --- | --- |
| 已经暂存，想保留文字但暂时不提交 | `git restore --staged -- hello.md` | 暂存区恢复到当前提交的版本，工作区保留 |
| 已跟踪的文件改坏了，确认放弃未暂存部分 | `git restore -- hello.md` | 用暂存区版本覆盖工作区，未暂存内容会丢失 |
| 只想读取某个旧文件 | `git show "002d38c:hello.txt"` | 只显示历史内容，当前文件不动 |
| 想在新分支研究过去的代码 | `git switch -c practice/old-fruits e9802fe` | 从旧提交创建分支，不移动 `main` |
| 刚提交到自己的分支，想重新组织提交 | `git reset --soft HEAD~1` | 撤回最近一次普通提交，改动保留在暂存区 |
| 已经共享了错误提交 | `git revert 提交ID` | 新建一个抵消指定改动的提交，保留已有历史 |

### Discard、reset 和 revert 如何区分

**Discard Changes** 是 VS Code 中放弃更改的操作。对于已跟踪文件，丢弃未暂存更改通常相当于从暂存区恢复工作区。如果丢弃的是未跟踪的新文件，文件本身可能被删除。Git 从未保存过的文字很难靠提交记录找回来。只想取消暂存时应选 **Unstage Changes**。

**reset** 在下面三个例子中都会把当前分支移到上一次普通提交。差别在于暂存区和工作区如何处理。只在自己尚未共享的历史上练习，先确认当前分支和 `git status`。

| 命令 | 暂存区 | 工作区 |
| --- | --- | --- |
| `git reset --soft HEAD~1` | 保持原样 | 保持原样 |
| `git reset --mixed HEAD~1` | 恢复到目标版本 | 保持原样，通常能看到未暂存的修改 |
| `git reset --hard HEAD~1` | 恢复到目标版本 | 已跟踪文件恢复到目标版本，未提交改动可能丢失，挡住目标路径的未跟踪文件也可能被删除 |

误移动了分支，先用 `git reflog` 找到之前的提交，再用 `git branch rescue/old-tip 提交ID` 为它保留一个名字。reflog 是本地引用的变动记录，不能保证找回从未提交的内容。

**revert** 适合别人已经拿到旧提交的场景。假设现在决定纠正水果清单，先用 `git show e9802fe -- fruits.txt` 核实改动，再在新的修正分支运行 `git revert e9802fe`。如果没有冲突，会产生一条去掉牛奶的新提交，之后整理 CNN 笔记的记录仍然保留。这里仅演示选择方法，仓库中的牛奶仍在。

> 撤销合并提交前要先查父提交。`git revert -m 1 合并提交ID` 表示把第一个父提交当作主线，反向应用该次合并相对主线引入的变化。这会影响以后重新合并同一批提交。`4556845` 对文件没有改动，无需用它练习撤销。这里的 `-m 1` 和 `git commit -m "说明"` 含义不同。

<a id="remote" name="remote"></a>

## GitHub 与协作

### 本地和远程有哪几个名字

| 名称 | 实际位置与含义 |
| --- | --- |
| `main` | 本地分支，自己提交或合并时会移动 |
| `origin` | 本地给远程仓库地址起的名字 |
| `origin/main` | 本地保存的远程跟踪引用，反映最近一次获知的远程主线 |
| GitHub 上的 `main` | 服务器上的实际分支，其他人推送后可能比本地记录更新 |

`git remote -v` 可以查看拉取和推送地址。已有 `origin` 时无需重复绑定。只有本地新建仓库、已确认目标且尚未关联时，才执行 `git remote add origin 仓库地址`。第一次推送主分支可用 `git push -u origin main` 建立上游关系。本仓库已有上游，后续本人使用 `git push origin main` 即可。

### fetch、pull 和 push 分别做什么

| 命令 | 结果 |
| --- | --- |
| `git fetch origin` | 下载远程更新并刷新远程跟踪引用，当前分支和工作文件保持原样 |
| `git pull --ff-only origin main` | 先抓取，再尝试把**当前分支**快进到远程主线的版本。要更新本地主线，先确认已切到 `main` |
| `git push origin main` | 把本地 `main` 推到远程同名分支，不会自动发布其他分支名 |

推送 `main` 时，已经合入它的工作分支提交也会随之上传。**不推送工作分支名，仍然会共享合入主线的内容和提交历史。** 提交前就要排除密钥、私人配置和不应公开的材料。

### 如何判断能不能直接推送

```powershell
git fetch origin
git branch -vv
git rev-list --left-right --count main...origin/main
git log --left-right --oneline main...origin/main
```

先确认 `fetch` 成功。计数的左列是本地 `main` 独有的提交数，右列是远程跟踪分支独有的提交数。

| 例子 | 读法 | 下一步 |
| --- | --- | --- |
| `0 0` | 两边一致 | 无需同步 |
| `2 0` | 本地领先两个提交 | 核对待发布内容后，由本人推送 |
| `0 2` | 本地落后两个提交 | 工作区干净时，切回 `main` 并执行 `git merge --ff-only origin/main` |
| `2 1` | 两边都有新提交 | 先检查双方历史，决定如何整合，避免强推覆盖远程 |

这里用 `--ff-only` 更新同一条主线，是为了在历史分叉时停下来检查。审核通过的**工作分支合入主线**时仍用 `--no-ff`。上次练习中，空提交和合并提交一共让本地领先两条，尽管文件内容一字未改。

### 出现冲突时怎样处理

两边都改了同一文件不一定冲突。Git 能自动合并许多不重叠的改动。若同一行被改成两个不同的值，或者一方删除文件、另一方又修改它，可能需要人工判断。

假设当前位于 `main`，正在合并一个笔记分支。主线把某句写成“审核后由本人推送”，工作分支写成“合并后自动推送”。两种做法会导致不同的发布行为，必须先决定保留哪种。

1. 运行 `git status` 和 `git diff --name-only --diff-filter=U`，列出冲突文件。VS Code 的合并编辑器可以查看双方版本。
2. 在这次普通合并中，Current 是当前 `main`，Incoming 是待合入的分支。文本冲突标记 `<<<<<<<` 和 `=======` 之间是当前版本，`=======` 和 `>>>>>>>` 之间是传入版本。
3. **本项目在这一步暂停。** 列出文件、位置、两边原文及各自影响，交给本人决定。不能把“全部接受双方”当作通用解法。
4. 决定后编辑最终内容，清除冲突标记，保存，再执行 `git add -- 冲突文件名`。用 `git diff --cached` 和 `git diff --cached --check` 复核，确认所有冲突均已处理且验证通过后执行 `git merge --continue`。
5. 若决定放弃本次正在进行的合并，用 `git merge --abort`。合并前有未提交改动时，未必能完整恢复，所以开始前应先确认工作区状态。

<a id="vscode" name="vscode"></a>

## VS Code 排查

按 `Ctrl + Shift + G` 打开源代码管理，左下角看当前分支。选中文件查看差异，点击文件旁的 `+` 暂存，点击已暂存文件旁的 `−` 取消暂存。在 Markdown 编辑器中按 `Ctrl + Shift + V` 打开预览。

| 遇到的现象 | 先检查什么 | 处理办法 |
| --- | --- | --- |
| 点击提交后一直等待 | 有没有打开 `COMMIT_EDITMSG` 标签页？ | 在第一行写提交说明，保存并关闭该编辑标签。只留下 `#` 注释会因说明为空而取消提交。终端可直接用 `git commit -m "说明"` |
| 一个文件同时出现在“更改”和“暂存的更改” | 暂存以后是否又改了文件？ | 比较 `git diff` 和 `git diff --cached`，决定是否重新暂存 |
| 建了分支却看不到彩色分叉 | 新分支是否有独立提交？是否快进合并？图里筛选了哪些分支？ | 用 `git log --graph --oneline --decorate --all` 对照。插件能改变显示样式，无法补出历史中不存在的合并节点 |
| 工作区干净，GitHub 仍是旧内容 | 本地是否只完成了提交？网页选的是哪个分支？ | 比较 `main`、`origin/main` 和网页上的提交 ID。工作分支按约定留在本地 |
| `git push` 报 `non-fast-forward` | 远程是否有本地未包含的提交？ | 先抓取并对照历史。不要直接强制推送 |
| 提示代理连接失败、域名无法解析 | 网络连接是否到达 GitHub？ | 检查网络和仓库代理配置。先用 `git ls-remote --heads origin` 测试读取远程引用 |
| 读取正常，发布时身份验证失败 | 当前账号有该仓库的写权限吗？ | 核对远程 URL、登录账号、凭据管理器和仓库权限。能浏览网页不代表 Git 推送已通过认证 |
| GitHub 上出现原样的公式命令 | 本地文本是否正常？网页预览和源码是否不同？ | 先查 UTF-8 和 Markdown 语法。简单数学符号可用 σ、Δ 和 `<sub>`、`<sup>`。图片使用相对路径，确认图片文件也已提交 |

<a id="quiz" name="quiz"></a>

## 只读练习

这些命令只查看已有记录，不会改动分支或工作文件。建议先猜结果，再打开答案。

```powershell
git show --name-status --oneline 3e921ba
git log --oneline 3917459..002d38c
git rev-list --count 002d38c..4556845
git diff --stat 002d38c 4556845
git log --first-parent --oneline -2 4556845
```

<details>
<summary>查看答案：为什么两条提交可以对应零个文件变化？</summary>

1. `3e921ba` 显示 `R100`，旧笔记改名时内容没变。
2. 从 `3917459` 到 `002d38c` 能看到两次提交，分别是修复符号和补充激活函数。
3. 从 `002d38c` 到 `4556845` 有两条新增提交，空提交 `74a9c34` 和合并提交 `4556845`。
4. 文件差异统计为空。`log` 追踪发生过哪些提交，`diff` 比较两个版本的文件内容。
5. 沿第一父提交向前看，结果依次是 `4556845` 和 `002d38c`。练习分支的空提交仍在历史里，只是这次查看时沿主线跳过了它。

</details>

## 官方资料

- [Git 状态简写](https://git-scm.com/docs/git-status) · [忽略规则](https://git-scm.com/docs/gitignore) · [合并选项](https://git-scm.com/docs/git-merge) · [分支配置](https://git-scm.com/docs/git-config)
- [恢复文件 restore](https://git-scm.com/docs/git-restore) · [移动分支 reset](https://git-scm.com/docs/git-reset) · [反向提交 revert](https://git-scm.com/docs/git-revert) · [拉取更新 pull](https://git-scm.com/docs/git-pull)
- [VS Code 分支与提交图](https://code.visualstudio.com/docs/sourcecontrol/branches-worktrees)
