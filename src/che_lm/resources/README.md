# 资源文件

## guifan_8105.txt

《通用规范汉字表》（国务院 2013 年 6 月 5 日公布，语委〔2013〕1 号）全部 8,105 字，一行一字、无空行，
按"一级字表 3,500 → 二级字表 3,000 → 三级字表 1,605"再按表内字序排列。`che_lm.build_vocab` 用它作为
词表汉字的保底集合。

来源与校验（2026-12-30）：
- 官方出处：[国务院公报](https://www.gov.cn/gongbao/content/2013/content_2481095.htm)、[教育部 PDF](http://www.moe.gov.cn/jyb_sjzl/ziliao/A19/201306/t20130601_186002.html)
- 机器可读副本（三份独立副本逐字比对完全一致，均为 8,105 字、无重复）：
  - [shengdoushi/common-standard-chinese-characters-table](https://github.com/shengdoushi/common-standard-chinese-characters-table)（level-1/2/3.txt）
  - [ben-hua/general_standard_chinese](https://github.com/ben-hua/general_standard_chinese)（gsc_level_1/2/3.txt）
  - [jaywcjlove/table-of-general-standard-chinese-characters](https://github.com/jaywcjlove/table-of-general-standard-chinese-characters)（data/characters.txt）

三级字表含 77 个扩展 A 区字（U+3400–U+4DBF）和 196 个扩展 B–F 区字（最大 U+2CE93），代码里统一按
`che_lm.vocab.is_hanzi` 识别，不要再用 `U+4E00–U+9FFF` 窄区间判断。
