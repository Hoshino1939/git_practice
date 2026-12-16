这是 Git 练习文件。
修改我，然后观察 git diff。
文件架构------.gitignore为.gitignore文件，主要用于指定Git在版本控制中应忽略的文件和目录。以下是该文件的内容
         |
          ---fruits.txt为练习commit的txt文件


          commit id 每次版本git通过哈希算法自动给出的分为长id和短id-----长e9802fee0c39fe8513e71e0154875cca99be90aa(自动补全)
                                                                 |
                                                                  ---短e9802fe
                让ai执行操作时可以直接复制对应的版本就行修改回退版本
                版本管理说明
                discard 放弃还没有commit的文件更改
                reset   把仓库强制回退到某个版本（多人禁止使用）
                revert  生成反向commit抵消掉某次commit（多人协作时优先使用revert进行回退更改）
对线上协作项目进行合并时应该先拉取线上项目和本地项目合并冲突后再推送到git上