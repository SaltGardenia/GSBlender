/**
 * Chinese translations, keyed by the English source string. `t('English text')`
 * returns the value here when the language is `zh`; anything missing falls back
 * to the English key, so the page is never blank.
 *
 * Scope: UI chrome + every prose string of the docs pages. API names, tool
 * names, arguments and code stay in English — they are identifiers.
 */
import toolDocs from '../tools.json'
import { TOOLS_CN } from './tools-cn'

export const zh: Record<string, string> = {
  Documentation: '文档',
  ') and': '）以及',
  '.': '。',
  'Filter tools': '筛选工具',
  'Every public tool with its description, signature and full parameter list. Deep-link any tool with':
    '全部公开工具，逐一给出说明、调用签名和完整参数表。任何工具都可用',
  'Read the evaluation chapter for which tool returns which family, and what it refuses to claim without GT.':
    '阅读评价章节，了解哪个工具返回哪一类指标，以及没有真值时它拒绝声称什么。',
  'The package exposes a console script (': '安装后会提供命令行入口（',
  'The remaining {n} chapters follow the plan ID ranges in order, then the':
    '余下的 {n} 章按清单 ID 顺序展开，之后',
  'Two shapes cover almost every add-on in the ecosystem: a mesh proxy with per-vertex data (the common “splat as vertices” trick), or a point cloud / geometry nodes object with custom attributes. GSBlender’s core reads both through the same bridge.':
    '生态里几乎所有插件都是两种形态：带逐顶点数据的网格代理（常见的“splat 当顶点”做法），或带自定义属性的点云 / 几何节点对象。GSBlender 的核心通过同一个桥接层读取二者。',
  'frames the whole object; the session keeps the camera so every later render uses the same pose until you move it.':
    '会把整个物体装进画面；会话会保留这台相机，之后每次渲染都用同一机位，直到你移动它。',
  'lists all {n} tools alphabetically by layer and group.': '按层与分组列出全部 {n} 个工具。',
  'tool reference': '工具参考',
  
  // ------------------------------------------------------------- phase 2 --
  'Tools in this chapter': '本章工具',
  'Developer documentation':
    '开发者文档',
  'Reliable reasoning over 3DGS assets':
    '对 3DGS 资产进行可靠推理',
  'The first phase taught the toolkit to operate a 3DGS asset. This phase makes it able to understand, reason about, modify and verify one: stable identities, surface relationships, version diffs, safety, active observation, grounding, joint diagnosis, material graphs and portable assets.':
    '第一阶段让工具包能够操作 3DGS 资产；这一阶段让它能够理解、推理、修改并验证资产：稳定身份、表面关系、版本差异、操作安全、主动观察、多模态定位、联合诊断、材质节点图与可移植资产。',
  'chapters':
    '章',
  'Every tool is verified on real assets.':
    '每个工具都在真实资产上验证过。',
  'tools/blender/verify_phase2_identity_surface.py runs all of these tools inside Blender on the reconstructions in data/ and fails the run when an invariant breaks, for example an id changing after compaction or a path leaving its surface.':
    'tools/blender/verify_phase2_identity_surface.py 会在 Blender 中对 data/ 里的重建资产依次运行这些工具，不变量一旦被破坏就让整次运行失败，例如压缩后 id 发生变化、或路径离开了它所在的表面。',
  'Identity tracking':
    '身份追踪',
  'Row indices are not identities. Every edit renumbers them, so the toolkit keeps a stable id and a lineage table per gaussian.':
    '行号不是身份。每次编辑都会重新编号，因此工具包为每个高斯保留稳定的 id 和一张谱系表。',
  'Deletion, compaction, duplication and merges all update the id table, so a region drawn before an optimisation still names the same surface afterwards.':
    '删除、压缩、复制与合并且都会更新 id 表，所以优化之前画出的区域，事后仍然指向同一块表面。',
  'When a selection is stale, resolve_stale_selection finds the live gaussian at the remembered position instead of silently selecting shifted rows.':
    '选择集失效时，resolve_stale_selection 会按记住的位置找到仍然存在的高斯，而不是悄悄选中位置已经错位的行。',
  'Surface relationship graph':
    '表面关系图',
  'Two gaussians can be millimetres apart and still belong to opposite sides of a handle. Edges here test the tangent plane, facing normals and local spacing.':
    '两个高斯可能只隔几毫米，却分属把手的两面。这里的边会同时检查切平面、法线朝向与局部间距。',
  'Normals are fitted from the geometry (local PCA, oriented away from the centre) so flat or identical splat orientations in a reconstruction do not collapse the graph.':
    '法线由几何本身拟合（局部 PCA，朝外定向），因此重建中朝向扁平或完全一致的高斯不会让图塌缩。',
  'Paths, geodesic distances, components and gap detection all run on the same graph, which makes them consistent with each other.':
    '路径、测地距离、连通分量与空洞检测都运行在同一张图上，彼此之间保持一致。',
  'Asset diff':
    '资产差异',
  'An edit succeeded is not the same as an edit did what you meant. The diff tools compare two objects, checkpoints or files.':
    '“编辑成功”不等于“编辑做对了”。差异工具会比较两个对象、检查点或文件。',
  'Gaussians are matched by stable id first and by position second, so versions written by another tool still line up.':
    '高斯先按稳定 id 匹配，再按位置匹配，因此由其他工具写出的版本也能对上。',
  'The material diff reports how many gaussians changed outside the region you meant to edit — the leak an agent usually misses.':
    '材质差异会报告有多少高斯在目标区域之外被改动——这是 Agent 最容易忽略的泄漏。',
  'Action safety':
    '操作安全',
  'The dangerous failure is an action that succeeds on the wrong gaussians. Every tool is classified, previewed and re-checked.':
    '最危险的失败是操作成功了、却改到了错误的高斯。因此每个工具都会被分类、预览并复查。',
  'Tools are read-only, reversible, destructive or external. Destructive tools need a one-shot approval token; parameter ranges, protected regions and size caps are enforced as soon as they are declared.':
    '工具分为只读、可逆、破坏性与外部四类。破坏性工具需要一次性审批令牌；参数范围、保护区域与影响上限一经声明即刻生效。',
  'Post-conditions re-check the committed state: undo must be possible and protected regions must not appear in what the action wrote.':
    '后置条件会复查提交后的状态：必须可以撤销，且受保护区域不能出现在这次操作写入的内容里。',
  'Active perception':
    '主动感知',
  'A turntable asks “what does it look like from here”. Active perception asks “which direction would teach me the most”.':
    '转台问的是“从这里看是什么样”，主动感知问的是“从哪个方向看能学到最多”。',
  'Uncertainty combines material (seen from one direction only), geometry (unseen or once-seen) and lighting (a highlight needs a second view).':
    '不确定性综合了材质（只从一个方向看到过）、几何（未见或只见过一次）与光照（高光需要第二个视角）三部分。',
  'A view is “observed” when a gaussian owns a pixel, not merely when its footprint reaches the frame — back faces of a dense surface reach every pixel.':
    '高斯“被观察到”是指它占据了某个像素，而不仅仅是它的投影落进了画面——致密表面的背面同样会落到每个像素上。',
  'Multimodal grounding':
    '多模态定位',
  'Text, an image, a point, a pixel, a box — every description ends in the same region, and a part keeps its name across mentions.':
    '文本、图像、点、像素、包围盒——每种描述最终都落到同一个区域，同一部件在多次提及之间保持同一个名字。',
  'Named parts resolve to their region by name or alias; property words (metallic, matte, bright, red) are measured on the asset.':
    '有名字的部件按名称或别名解析到区域；属性词（金属、哑光、明亮、红色）则直接在资产上测量。',
  'Model-backed grounding (SAM-style text prompters, reference-image matchers) plugs in through an embedder when the toolkit cannot measure the description itself.':
    '当工具包无法自行测量该描述时，可以接入模型作为 embedder（SAM 类文本提示分割、参考图匹配）。',
  'Joint diagnosis':
    '联合诊断',
  'A symptom has several causes. Every candidate comes with evidence, a confidence and the experiment that would settle it.':
    '一个症状往往有多个原因。每个候选原因都附带证据、置信度，以及能定论它的实验。',
  'A cause only reaches high confidence when a measurement isolates it; otherwise the confidence stays low and the recommendation says which experiment separates it from the alternative.':
    '只有当某个测量能把原因隔离出来时，它的置信度才会升高；否则置信度保持较低，建议会说明哪个实验能把它和另一种解释区分开。',
  'The highlight checks render the region under two environments: a highlight that does not move with the light is not a highlight.':
    '高光检查会在两种环境下渲染该区域：不随光移动的高光就不是高光。',
  'Material graph and IR':
    '材质节点图与 IR',
  'Blender materials are node trees; the rasteriser and IRGS want eight numbers. The material IR sits between them, with explicit adapters.':
    'Blender 材质是节点树，而光栅化器与 IRGS 只需要几个数值。材质 IR 位于两者之间，并通过显式适配器转换。',
  'Graphs are validated (missing output link, cycles, unsupported nodes) before they are applied, and baked into per-gaussian albedo / roughness / metallic for the gaussian adapters.':
    '节点图在应用之前会先校验（缺少输出连线、存在环、含不支持的节点），然后为高斯适配器烘焙成逐高斯的 albedo / 粗糙度 / 金属度。',
  'When Blender is available the same graph is written to a real material; otherwise the IR records exactly what would have been created.':
    'Blender 可用时，同一张图会写入真实材质；否则 IR 会准确记录本应创建的内容。',
  'Interoperability':
    '互操作',
  'One asset description, versioned, written next to the data: representation, units, frame, SH degree, norms, material space, ids and regions.':
    '一份版本化的资产描述，与数据写在一起：表示形式、单位、坐标系、SH 阶数、法线约定、材质参数空间、id 与区域。',
  'PLY, NPZ and the compact SPLAT record are read and written; 3DGS and 2DGS convert by flattening or restoring the thinnest axis, and the spec records which convention is in use.':
    'PLY、NPZ 与紧凑的 SPLAT 记录都可读写；3DGS 与 2DGS 通过压扁或恢复最薄轴互转，spec 会记录当前使用的约定。',
  'A consumer states what it needs (representation, SH degree, normal convention) and validate_asset_compatibility answers from the spec instead of guessing.':
    '使用方声明自己的需求（表示形式、SH 阶数、法线约定），validate_asset_compatibility 会依据 spec 回答，而不是靠猜测。',
// ---------------------------------------------------------------- chrome --
  'Search tools and pages': '搜索工具与页面',
  Search: '搜索',
  'Search ({mod} K)': '搜索（{mod} K）',
  'Search tools, modules and concepts…': '搜索工具、模块与概念…',
  'Search documentation': '搜索文档',
  'Nothing matches “{q}”.': '没有匹配“{q}”的内容。',
  'Filter {n} tools by name or description…': '按名称或说明筛选 {n} 个工具…',
  'Type to search.': '输入以开始搜索。',
  API: '接口',
  PAGE: '页面',
  '↑↓ move': '↑↓ 选择',
  '↵ open': '↵ 打开',
  'esc close': 'esc 关闭',
  'Open navigation': '打开导航',
  'Toggle navigation': '显示/隐藏导航',
  'Switch to {language}': '切换到{language}',
  'Close navigation': '关闭导航',
  'Collapse navigation': '收起导航',
  'You are here: {page}': '当前位置：{page}',
  'Repository on GitHub': 'GitHub 仓库',
  Theme: '外观',
  Light: '浅色',
  Dark: '深色',
  'Match system': '跟随系统',
  'Switch to dark mode': '切换到深色模式',
  'Switch to light mode': '切换到浅色模式',
  Language: '语言',
  English: '英文',
  'Start': '开始',
  'Modules': '模块',
  'Reference': '参考',
  'All tools': '全部工具',
  'On this page': '本页目录',
  'Previous': '上一章',
  'Next': '下一章',
  'Skip to content': '跳到正文',
  'Copy a link to this section': '复制本节链接',
  'Copy code': '复制代码',
  Copy: '复制',
  Copied: '已复制',
  'GSBlender v{version} · MIT License': 'GSBlender v{version} · MIT 许可证',
  '{n} tools': '{n} 个工具',
  'v{version}': 'v{version}',
  'Tool reference': '工具参考',
  Architecture: '架构',
  Reliability: '可靠性',


  // ------------------------------------------------------------- reliability --
  'Every round of end-to-end testing leaves a contract behind.': '每一轮端到端测试都会留下一条契约。',
  'The suite is run against real reconstructions, not just fixtures. What it broke is listed here with the behaviour that now holds — each entry is pinned by a regression test, so the answer cannot quietly drift.':
    '测试在真实重建资产上跑，而不只是夹具。这里列出每轮测坏的地方以及现在成立的行为——每一条都有回归测试固定，答案不会悄悄漂移。',
  'The contracts': '这些契约',
  'One region, one size': '一个区域只有一种大小',
  'A region readout counts the rows that are alive. Deleting three gaussians out of a 3000-row region makes it 2997 everywhere — the info, the statistics, the list and the selection — while the stored mask keeps all 3000 rows, because a deletion does not change what the region is.':
    '区域读数只数还活着的行。3000 行的区域删掉 3 个高斯后，信息、统计、列表和选择四处都变成 2997；存储的掩膜仍保留全部 3000 行，因为删除并不改变区域的定义。',
  'Every row layout reads': '任何行布局都能读',
  'Rows are renumbered by a compaction, appended by a duplication and cropped by a save. A region mask written for an older layout is laid over the object’s current rows before it is indexed — on every read, never written back — so no reader raises IndexError after a structural edit and no read changes what the region is.':
    '压缩会重排行，复制会追加行，保存会裁剪行。旧布局写下的区域掩膜在索引之前先铺到物体当前的行数上，所以结构编辑之后没有读数会抛 IndexError。',
  'A region keeps its history': '区域保留它的来历',
  'After a split or a rename the old name is gone but the gaussians are not. Lineage matches the snapshot by stable id and reports where they went instead of calling them dead.':
    '拆分或改名之后旧名字没了，高斯并没有。血缘按稳定 id 匹配快照，报告它们去了哪里，而不是当作全部消失。',
  'What you save is what you load': '存进去什么，读出来就是什么',
  'A tombstoned row stays deleted through a PLY round trip, and region annotations say what kind of file they were given: a missing file, a file that is not JSON and a JSON without regions each get their own error code.':
    '软删除的行经过 PLY 往返仍是删除状态；区域标注会说明拿到的是什么样的文件：文件不存在、不是 JSON、JSON 里没有 regions 表，各有自己的错误码。',
  'The budget and the pause stop edits': '预算与暂停真正拦住编辑',
  'A budget of N allows exactly N edits; the N+1-th is refused with code budget. A paused run refuses edits but still answers reads. reset_operation_budget gives a stopped run a new budget and puts it back to running.':
    '预算为 N 就恰好允许 N 次编辑，第 N+1 次以 code budget 拒绝。暂停的任务拒绝编辑但仍回答读数；reset_operation_budget 给停止的任务新的预算并恢复运行。',
  'Errors say what to do': '报错说清下一步',
  // rounds 10: the contracts the sweep and the workflow scenarios added --
  'round 4': '第 4 轮',
  'round 5': '第 5 轮',
  'round 6': '第 6 轮',
  'round 9': '第 9 轮',
  'round 10': '第 10 轮',
  'Focusing an object makes it the one you edit': '对准哪个对象，之后的编辑就改哪个',
  'With two assets open, focusing one and then editing without naming an object edited whichever asset was loaded first. Focusing now makes its object the active one, the result names it, and list_objects says which one that is.':
    '同时开着两个资产时，对准其中一个再不带对象名地编辑，改的是最先载入的那个。现在对准即设为活动对象，返回值带上对象名，list_objects 也说明哪个是活动的。',
  'A resolution is a size, however it is written': '分辨率就是尺寸，怎么写都行',
  'One number means a square, (w, h) is kept, and a string from a JSON client is parsed: "256", "256x256", "256,256". The camera generators and the region close-up read it the same way, so a plan that asks for 256 gets 256.':
    '一个数表示正方形，(w, h) 原样使用，JSON 客户端传来的字符串也会解析："256"、"256x256"、"256,256"。相机生成器和区域特写用同一个规则，要 256 就是 256。',
  'A checkpoint restore is a step you can undo': '恢复检查点是可以撤销的一步',
  'Undoing right after restoring a checkpoint used to replay a step the checkpoint had already written over — nothing changed. The restore is now the last step: an undo puts back the state it replaced, and later edits undo back to the checkpoint first.':
    '恢复检查点之后马上撤销，原先会重放一个已被检查点覆盖的步骤——什么都没变。现在恢复就是历史里的最后一步：撤销回到它替换掉的状态，之后再做编辑则先撤销回检查点。',
  'A region can be put back to what it was': '区域能退回到原来的值',
  'The undo point of a region edit is the value the region had before it. The estimators write regions too and now record that value like the editing tools, so "estimate, dislike it, put it back" works for an estimated region as well.':
    '区域编辑的撤销点是区域编辑前的值。估计器也会写区域，现在和编辑类工具一样记录这个值，所以"估计→不满意→退回"对估计出来的区域同样成立。',
  'An answer names the tool that changes it': '回答会指出能改变它的工具',
  'No confidence yet is an answer, not an error — and it names the two tools that record one. The estimate_* tools do not, so a plan that followed the old hint ran estimate_roughness and got the same answer again.':
    '还没有置信度是一个回答而不是错误——并且会点名两个会写入置信度的工具。estimate_* 并不写，照旧提示跑 estimate_roughness 只会得到同一个回答。',
  'The catalogue and the SDK are the same list': '目录和 SDK 是同一份清单',
  'execute_action, the HTTP API and MCP resolve a tool by name through the catalogue. A method that existed but had no catalogue entry could not be called through any of them; a test now keeps the two lists equal in both directions.':
    'execute_action、HTTP API 和 MCP 都通过目录按名字解析工具。方法存在但目录里没有条目，这些入口就都调不到；现在有测试保证两边双向一致。',
  'The first call of a fresh session names the way out, a missing active object names the objects that exist, and a misspelt name lists the ones that do.':
    '新会话的第一次调用会说明怎么开始；缺少活动对象时会列出已有的对象；名字拼错时会列出存在的名字。',
  'The HTTP API is part of the contract': 'HTTP API 也是契约的一部分',
  'A remote agent gets the same envelope whether the call worked or not, and the status code says which kind of failure it hit:':
    '远程 agent 无论调用成功与否都拿到同样的信封，状态码说明遇到了哪一类失败：',
  'the tool ran': '工具执行成功',
  'bad argument, wrong keyword, wrong type': '参数错误、关键字不对、类型不对',
  'destructive tool without an approval': '破坏性工具没有审批',
  'unknown object / region / checkpoint or unknown tool': '对象 / 区域 / 检查点或工具名不存在',
  'paused, budget spent, nothing to undo or redo': '已暂停、预算用尽、没有可撤销或重做的步骤',
  'The same tools, grouped by layer, are in the': '同样的工具按层分组在',
  'focus_object frames the whole object and makes it the active one, so a later call that leaves object_id out edits the asset you just looked at (list_objects says which). The session keeps the camera, so every later render uses the same pose until you move it.':
    'focus_object 框住整个对象并把它设为活动对象，之后不带 object_id 的调用改的就是刚看过的资产（list_objects 会说明是哪个）。会话保留相机，后续渲染沿用它，直到你移动相机。',

  ', and the reasoning layers are described in': '，推理相关分层见',
  'Body carries': '响应体包含',
  'Conventions first.': '先看约定。',
  'Quaternion order, image row order and camera basis are the three things that go wrong silently; they are published once in sdk.conventions() and every tool follows the same table.': '四元数顺序、图像行序和相机基是三个会静默出错的地方；它们在 sdk.conventions() 里公开一次，所有工具遵循同一张表。',
  Reasoning: '推理',
  'When': '情形',

  'result, action_id and state_version': 'result、action_id 与 state_version',
  'unknown object, region, checkpoint or tool name': '对象、区域、检查点或工具名不存在',
  // ------------------------------------------------------------- page shell --
  Overview: '概览',
  'Quick start': '快速开始',
  Concepts: '概念',
  '3DGS plugins': '3DGS 插件',
  'Blender integration': 'Blender 集成',
  Blender: 'Blender',
  Core: '核心与场景理解',
  Perception: '感知',
  Selection: '选择与区域',
  'Material Editing': '材质编辑',
  Geometry: '几何编辑',
  Rendering: '物理渲染',
  Evaluation: '质量评价',
  History: '历史与控制',
  'What GSBlender is and what it covers': 'GSBlender 是什么，覆盖哪些能力',
  'Load, observe, edit, evaluate in five minutes': '五分钟完成加载、观察、编辑与评价',
  'Layers, sessions, render paths and the return protocol': '分层、会话、两条渲染路径与返回协议',
  'Every tool with parameters': '全部工具及其参数',
  'Regions, materials, ID maps, confidence, transactions': '区域、材质、ID 图、置信度与事务',
  'Native gaussian add-ons, import and viewport rendering': '原生高斯插件、导入与视口渲染',
  'Scene bridge, Cycles parity, material write-back': '场景桥接、Cycles 对齐与材质回写',

  'Core & Scene Understanding': '核心与场景理解',
  'Selection & Regions': '选择与区域',
  'Geometry Editing': '几何编辑',
  'Physical Rendering': '物理渲染',
  'History & Control': '历史与控制',
  'Inspect the asset: geometry, appearance, material status and spatial statistics.':
    '检视资产：几何、外观、材质状态与空间统计。',
  'Cameras, view trajectories and every AOV an agent needs to look at an object.':
    '相机、视角轨迹，以及 Agent 观察物体所需的全部 AOV。',
  'Pick gaussians from rules or from what you see, then organise them into regions.':
    '按规则或按所见选择高斯，再组织成区域。',
  'Read, constrain, smooth, estimate and rebuild PBR material over gaussians and regions.':
    '在高斯与区域上读取、约束、平滑、估计并重建 PBR 材质。',
  'Move, rotate and repair gaussian geometry, including 2DGS disk frames.':
    '移动、旋转与修复高斯几何，包括 2DGS 圆盘坐标系。',
  'Metallic-GGX BRDF, HDRI and direct lights, component AOVs and the IRGS adapter.':
    'Metallic-GGX BRDF、HDRI 与直接光、分量 AOV，以及 IRGS 适配器。',
  'Image, material and relighting metrics, always labelled by ground-truth availability.':
    '图像、材质与重光照指标，始终标注是否有真值。',
  'Transactional edits, undo, checkpoints, budgets and verify-before-commit.':
    '事务化编辑、撤销、检查点、预算，以及提交前验证。',
  'Back to top': '返回顶部',
  'Four layers and a strict protocol. Knowing these three ideas — one session, two render paths, three verdicts — is enough to predict what any tool in this library will do.':
    '四层结构与一套严格的协议。理解这三个概念——一个会话、两条渲染路径、三种判定——就足以预测这个库里任何工具的行为。',
  ', including the reasoning, diagnostic and delivery layers that used to have their own page.':
    '，包括原本有独立页面的推理、诊断与交付各层。',

  // ------------------------------------------------------ reasoning layers --
  // titles are the chapter names; the short forms are the tool rail's labels
  'Identity & Lineage': '身份与谱系',
  Identity: '身份',
  'Surface Graph & Components': '表面图与部件',
  Surface: '表面',
  'Asset Diff': '资产差异',
  Diff: '差异',
  'Action Safety': '操作安全',
  Safety: '安全',
  // short label: "Observe" is already the overview's Observe/Edit/Prove card
  'Active Observation': '主动观察',
  Observation: '主动观察',
  Grounding: '多模态定位',
  'Joint Diagnosis': '联合诊断',
  Diagnosis: '诊断',
  'Material Graph': '材质节点图',
  Graph: '节点图',
  'Asset Interop': '资产互通',
  Interop: '互通',
  'Scan Quality': '扫描质量',
  Scan: '扫描',
  'Quality Audit & Repair': '质量审计与修复',
  Audit: '审计',
  Delivery: '交付',
  Deliverables: '产物',
  'Production Pipeline': '生产流水线',
  Pipeline: '流水线',

  // ------------------------------------------------------- reasoning subtitles --
  'Stable gaussian ids, lineage, matching and stale-selection repair across edits.':
    '稳定的高斯 id、谱系、匹配，以及编辑后失效选择的修复。',
  'Adjacency, components, paths and geodesic distance; split an asset into parts.':
    '邻接、连通分量、路径与测地距离；把资产拆成可操作的部件。',
  'What changed between two versions: attributes, geometry, materials, structure, renders.':
    '两个版本之间改了什么：属性、几何、材质、结构与渲染。',
  'Preview, scope, protected regions, approvals and post-condition checks before a commit.':
    '提交前的预览、范围约束、保护区域、审批与后置条件检查。',
  'Uncertainty, coverage and the next best view; plan a sequence instead of hoping.':
    '不确定性、覆盖度与下一个最佳视角；规划观察序列而不是碰运气。',
  'Text, image, point and box all resolve to the same region; aliases and ambiguity.':
    '文本、图像、点与框都落到同一个区域；别名与歧义消解。',
  'Material, geometry and lighting errors that look alike, ranked by evidence.':
    '外表相似却成因不同的材质、几何与光照错误，按证据排序。',
  'A node tree over the gaussians: read, edit, procedural nodes, bake and validate.':
    '高斯之上的节点树：读取、编辑、程序化节点、烘焙与校验。',
  'Import, export, convert and check compatibility across PLY, SPLAT and NPZ.':
    '在 PLY、SPLAT 与 NPZ 之间导入、导出、转换并检查兼容性。',
  'Classify and repair capture artefacts, assess completeness, fill gaps, optimize density.':
    '分类并修复采集瑕疵、评估完整度、补洞、优化密度。',
  'One findings list across geometry, structure, material and lighting, then repair it.':
    '把几何、结构、材质与光照问题汇成一份清单，再逐项修复。',
  'Animation, exploding views, scene rigs, platform exports and named versions.':
    '动画、爆炸视图、场景机位、平台导出与命名版本。',
  'Register what a run produces, check the checklist and finish the task.':
    '登记一次运行产出的内容，核对清单并完成任务。',
  'The whole run under one gated call: diagnose, observe, structure, material, verify, deliver.':
    '一次带门禁的调用跑完整流程：诊断、观察、结构化、材质、验证、交付。',

  // -------------------------------------------------------------- tool groups --
  Scene: '场景',
  'Gaussian attributes': '高斯属性',
  'Camera control': '相机控制',
  'View generation': '视角生成',
  'Rendering & AOVs': '渲染与 AOV',
  'Rule-based selection': '规则选择',
  'Visual selection': '视觉选择',
  'Semantic selection': '语义选择',
  Regions: '区域',
  Read: '读取',
  Edit: '编辑',
  'Constraints & smoothing': '约束与平滑',
  Reconstruction: '重建',
  '2DGS surfaces': '2DGS 表面',
  Validation: '校验',
  'Render control': '渲染控制',
  'Environment & lights': '环境与灯光',
  'Physical pipeline': '物理渲染管线',
  'Image metrics': '图像指标',
  'Material metrics': '材质指标',
  Relighting: '重光照',
  Diagnostics: '诊断',
  Checkpoints: '检查点',
  parameters: '个参数',
  required: '必填',
  groups: '个分组',
  chapter: '章节',

  // ----------------------------------------------------------------- overview --
  'GSBlender · developer documentation': 'GSBlender · 开发者文档',
  '3D Gaussian Splatting that agents can read, edit and check.':
    'Agent 能读懂、能修改、能自检的 3D Gaussian Splatting。',
  'GSBlender is a Python toolkit for inspecting, editing, rendering and evaluating 3DGS / 2DGS assets — headless, or inside Blender. It gives an agent one task-oriented API over four transports and keeps the decision (“make the handle metallic”) separate from the operation’s correctness.':
    'GSBlender 是一个 Python 工具包，用于检视、编辑、渲染与评价 3DGS / 2DGS 资产——可以无头运行，也可以跑在 Blender 里。它给 Agent 一套面向任务的 API（四种接入方式），并把“决定做什么”（把把手改成金属）与“操作是否正确”分开。',
  modules: '个模块',
  tools: '个工具',
  transports: '种接入方式',
  'only core dependency': '唯一的核心依赖',
  'Browse {n} tools': '浏览 {n} 个工具',
  'The split this library makes': '这个库做的切分',
  'Agents are good at what to do and bad at holding millions of indices in their head. So GSBlender never asks a model to touch gaussian attributes directly: regions, materials, checkpoints and verification live in the toolkit, and the model only names the intent.':
    'Agent 擅长决定“做什么”，却不擅长记住几百万个索引。所以 GSBlender 从不要求模型直接操作高斯属性：区域、材质、检查点与验证都由工具包负责，模型只需要说出意图。',
  'intent, not indices': '说的是意图，不是索引',
  'Eight modules': '八个模块',
  'Each chapter follows one ID range from the development plan, lists every tool with its parameters, and links back to the example in the repository.':
    '每一章对应开发清单中的一段 ID，列出该段全部工具及其参数，并指回仓库里的示例。',
  'An honest first hour': '诚实的第一小时',
  Observe: '观察',
  'Orbit, turntable and adaptive views; RGB, depth, normal, albedo, roughness, metallic and integer Gaussian-ID maps from the same camera.':
    '环绕、转台与自适应视角；同一相机输出 RGB、深度、法线、albedo、粗糙度、金属度与整数 Gaussian-ID 图。',
  'Select by rule or by what you see, name regions, set material at three granularities, and smooth without bleeding across a seam.':
    '按规则或按所见选择，给区域命名，在三种粒度上设置材质，平滑时不会越过接缝。',
  'Prove it': '证明它',
  'Edits are transactional and undo is exact. Metrics are labelled appearance / material accuracy / physical consistency instead of being blended together.':
    '编辑是事务化的，撤销是精确的。指标分别标注为外观 / 材质精度 / 物理一致性，而不是混在一起。',
  'Constraints worth knowing early': '值得早点知道的约束',
  'Headless first.': '无头优先。',
  'The core needs only NumPy: rasteriser, ID maps and every metric run without Blender. Cycles parity and scene reads are an optional bridge.':
    '核心只需要 NumPy：光栅化器、ID 图与全部指标都能脱离 Blender 运行。Cycles 对齐与场景读取是可选的桥接层。',
  'Two image spaces.': '两套图像空间。',
  'The view-space rasteriser and the physical (IRGS-style) renderer never share a buffer, and neither is presented as the other.':
    '视空间光栅化器与物理（IRGS 风格）渲染器从不共用缓冲区，也不会互相冒充。',
  'Missing ground truth is stated.': '缺少真值会被明确说明。',
  'Tools that need material GT say so; without it you get plausibility and consistency, clearly labelled.':
    '需要材质真值的工具会明说；没有真值时给出的是合理性与一致性，并明确标注。',

  // --------------------------------------------------------------- quickstart --
  'From a PLY to a verified material edit.': '从一个 PLY 到一次可验证的材质编辑。',
  'Five minutes, no Blender required. Install the toolkit, load a reconstruction, observe and edit a region, then ask the toolkit whether the result still holds together.':
    '五分钟，不需要 Blender。安装工具包、加载重建结果、观察并编辑一个区域，再让工具包检查结果是否仍然站得住。',
  Install: '安装',
  'The package exposes a console script (gsblender) and python -m gsblender.':
    '安装后会提供命令行入口（gsblender），也可以用 python -m gsblender。',
  'Load and look': '加载并观察',
  'focus_object() frames the whole object; the session keeps the camera so every later render uses the same pose until you move it.':
    'focus_object() 会把整个物体装进画面；会话会保留这台相机，之后每次渲染都用同一机位，直到你移动它。',
  'Observe like an agent': '像 Agent 一样观察',
  'The ID map is integer-valued, not an RGB encoding: gaussian indices up to millions stay exact, which is what makes region edits reliable.':
    'ID 图是整数图，不是 RGB 编码：大到百万级的高斯索引依然精确，这才让区域编辑可靠。',
  'Select, name, edit': '选择、命名、编辑',
  'A screen polygon becomes a 3D set through the Gaussian ID map and (optionally) multi-view voting, so a single view cannot leak background gaussians into the selection.':
    '屏幕多边形经 Gaussian ID 图（以及可选的多视角投票）转换成三维集合，所以单个视角不会把背景高斯漏进选择里。',
  'Check, undo, report': '检查、撤销、出报告',

  // ------------------------------------------------------------- module pages --
  'What this module does': '这个模块做什么',
  Tools: '工具',
  'Module conventions': '模块约定',
  'Filter {n} tools…': '筛选 {n} 个工具…',
  Convention: '约定',
  'What it means here': '在这里的含义',
  'Every argument is a keyword': '所有参数都是关键字参数',
  'tools accept object_id, region_id or indices; omitting all three uses the current selection':
    '工具接受 object_id、region_id 或 indices；三者都不传时使用当前选择',
  'Results are JSON-safe dicts': '返回值是 JSON 安全的字典',
  'numpy arrays are stringified only when large; numbers are floats':
    '只在数组很大时做摘要；数值都是浮点数',
  'Mutations return action ids': '修改类操作返回 action id',
  'pass them to get_operation_detail() or undo_action()': '可用于 get_operation_detail() 或 undo_action()',
  'Errors are typed': '错误是强类型的',
  'TargetNotFound · ValidationError · OutOfBudget': 'TargetNotFound · ValidationError · OutOfBudget',

  // core chapter
  'The entry point for an agent: what is in the scene, what the gaussians carry, and which attributes can be written. get_object_info() returns the scene description — counts, ranges, SH degree, material sources — not raw PLY rows.':
    'Agent 的入口：场景里有什么、高斯带着哪些属性、哪些属性可以写。get_object_info() 返回的是场景描述——数量、范围、SH 阶数、材质来源——而不是原始 PLY 行。',
  'Where material comes from.': '材质从哪里来。',
  'A PLY carries geometry and SH, not PBR values. get_gaussian_material() reports the source of every parameter (initial_sh_dc, heuristic, estimated, edited) instead of implying a reconstruction that did not happen.':
    'PLY 只有几何与 SH，没有 PBR 数值。get_gaussian_material() 会报告每个参数的来源（initial_sh_dc、heuristic、estimated、edited），而不是暗示一次并不存在的重建。',

  // perception chapter
  'Cameras are first-class: get_camera_info() returns intrinsics and extrinsics, and the same pose drives the rasteriser, the physical renderer and the Cycles bridge. View generation covers rings, turntables with elevation, sphere sampling and adaptive sampling of what is still unobserved.':
    '相机是一等公民：get_camera_info() 返回内参与外参，同一机位同时驱动光栅化器、物理渲染器与 Cycles 桥接层。视角生成覆盖环拍、带俯仰的转台、球面采样，以及对仍未观察区域的补采。',
  'Right: SH colour from the rasteriser. Left: the integer Gaussian-ID map — every pixel names the gaussian that owns it, which is what makes screen selections exact.':
    '右：光栅化器算出的 SH 颜色。左：整数 Gaussian-ID 图——每个像素都标出所属高斯，这正是屏幕选择能够精确的原因。',

  // selection chapter
  'Rule-based selection (position, bounds, normal, opacity, scale, visibility) and visual selection (polygon, brush, mask, region id) share one mask; regions are the durable form. Two label spaces are kept apart on purpose: component regions (parts) and material regions (surface zones) — a part can hold several material zones and a material can span parts.':
    '规则选择（位置、包围盒、法线、透明度、尺度、可见性）与视觉选择（多边形、画笔、掩膜、区域 ID）共用同一个掩膜；区域是持久形态。两套标签空间刻意分开：组件区域（零件）与材质区域（表面分区）——一个零件可以包含多个材质分区，一种材质也可以跨越多个零件。',

  // material chapter
  'Material is read, constrained, smoothed, estimated and reconstructed. Set it on one gaussian, a set, or a region; smoothing weights distance by normal agreement and region label so a handle is never averaged into the shell behind it.':
    '材质可以被读取、约束、平滑、估计与重建。可以在单个高斯、一组高斯或一个区域上设置；平滑会按法线一致性与区域标签加权，所以把手永远不会被平均进它背后的壶身。',
  'Metallic, roughness and albedo (right to left) for one pose. These are per-gaussian parameters splatted through the same geometry, so they line up with the RGB view pixel for pixel. Metallic is stored as a scalar and reads as a dark surface on purpose: its value is the outline, not the colour.':
    '同一机位下的金属度、粗糙度与 albedo（从右到左）。它们是逐高斯参数、经由同一几何光栅化得到，因此和 RGB 视图逐像素对齐。金属度是标量，画面偏暗是刻意的：它的数值靠轮廓体现，而不是颜色。',

  // geometry chapter
  'Geometry editing stays local: move/rotate/scale, region transforms, deletion, duplication and repair. For 2DGS the disk normal and tangent frame are explicit, and normal estimates can be refitted and repaired.':
    '几何编辑保持在局部：移动 / 旋转 / 缩放、区域整体变换、删除、复制与修复。2DGS 下圆盘法线与切平面是显式存储的，法线估计可以重拟合与修复。',
  '2DGS disks.': '2DGS 圆盘。',
  'Residual 2DGS splats are extremely flat; the rasteriser treats visible splats as resolution-aware isotropic surfels by default so surfaces stay closed.':
    '残留的 2DGS splat 极其扁平；光栅化器默认把可见 splat 当作分辨率感知的各向同性 surfel，以保持表面闭合。',

  // rendering chapter
  'The physical path is an adapter, not a shader graph: a Metallic-GGX BRDF plus environment lighting produces direct / indirect / diffuse / specular components, and the result is what the relighting metrics run on.':
    '物理路径是一个适配器，而不是着色器节点图：Metallic-GGX BRDF 加上环境光照，产出直接 / 间接 / 漫反射 / 镜面分量，重光照指标正是基于它计算。',
  'One pose, four renders (right to left): studio (full), specular component only, outdoor, indoor. Same geometry, different light — which is why relighting results are reported separately.':
    '同一机位，四张渲染（从右到左）：棚拍（完整）、仅镜面分量、室外、室内。几何相同、光照不同——所以重光照结果单独报告。',

  // evaluation chapter
  'Three metric families, never mixed: appearance (fit to a reference image), material accuracy (needs material GT), and physical consistency (cross-view and relighting behaviour). diagnose_scene() turns them into issues with severity and suggested actions.':
    '三类指标从不混用：外观（与参考图的吻合度）、材质精度（需要材质真值）、物理一致性（跨视角与重光照表现）。diagnose_scene() 把它们整理成带严重度与建议动作的问题列表。',

  // history chapter
  'Every mutation is recorded with before/after snapshots of the touched fields, plus the render and metrics if the caller supplied them. Undo is exact; rollback replays history to an iteration; checkpoints capture whole-object state and regions.':
    '每次修改都会记录所触及字段的前后快照；如果调用方提供了渲染与指标，也会一并记录。撤销是精确的；回滚把历史重放到某个迭代；检查点保存整个对象的状态与区域。',

  // -------------------------------------------------------------- architecture --
  'One session, two render paths, three verdicts.': '一个会话、两条渲染路径、三种判定。',
  'Four layers and a strict protocol. Knowing these three ideas is enough to predict what any tool in this library will do.':
    '四层结构加一套严格协议。理解这三个概念，就能预判这个库里任何工具的行为。',
  Layers: '分层',
  Layer: '层',
  Package: '包',
  Owns: '负责',
  Chapters: '章节',
  'data model, PLY IO, scene reads, spatial search': '数据模型、PLY 读写、场景读取、空间检索',
  'cameras, view generation, rasteriser, AOV + ID maps': '相机、视角生成、光栅化器、AOV 与 ID 图',
  'rule / visual selection, material regions': '规则 / 视觉选择、材质区域',
  'PBR material, geometry and 2DGS disk frames': 'PBR 材质、几何与 2DGS 圆盘坐标系',
  'BRDF adapters, environment, physical pipeline': 'BRDF 适配器、环境光照、物理渲染管线',
  'metrics, diagnostics, reports': '指标、诊断、报告',
  'action log, transactions, checkpoints, budgets': '操作日志、事务、检查点、预算',
  'Python SDK, MCP, HTTP, CLI, Blender bridge': 'Python SDK、MCP、HTTP、CLI 与 Blender 桥接',
  'Agent API': 'Agent 接口',
  'A session is the only stateful thing': '会话是唯一有状态的东西',
  'Every transport wraps exactly one Session: the loaded gaussian objects, cameras, regions, the action log and the renderer backends. Mutations bump state_version, which every response carries — that is how an agent knows whether its view of the world is still valid.':
    '每种接入方式都恰好包着一个 Session：已加载的高斯对象、相机、区域、操作日志与渲染后端。每次修改都会让 state_version 加一，每个响应都带着它——Agent 由此判断自己对世界的认识是否还有效。',
  'SessionConfig is small on purpose: renderer mode, default resolution and FOV, a frame-cache budget, and the optional Blender connection.':
    'SessionConfig 刻意保持精简：渲染模式、默认分辨率与视场角、帧缓存预算，以及可选的 Blender 连接。',
  'Two image spaces': '两套图像空间',
  'Blender’s viewport and a physically shaded preview are different pictures. GSBlender keeps them apart instead of pretending they agree:':
    'Blender 视口和物理着色预览是两张不同的图。GSBlender 把它们分开，而不是假装二者一致：',
  Path: '路径',
  'What it is': '是什么',
  'Used for': '用于',
  'View space (raster)': '视空间（光栅）',
  'splat rasteriser: SH colour + alpha, depth, ID maps': 'splat 光栅化器：SH 颜色 + alpha、深度、ID 图',
  'selection, coverage, ID ↔ pixel mapping': '选择、覆盖率、ID ↔ 像素映射',
  'Physical (IRGS-style)': '物理（IRGS 风格）',
  'G-buffer + Metallic-GGX BRDF + environment + direct lights': 'G-buffer + Metallic-GGX BRDF + 环境光 + 直接光',
  'material checks, relighting, specular / diffuse AOVs': '材质检查、重光照、镜面 / 漫反射 AOV',
  'Cycles (Blender bridge)': 'Cycles（Blender 桥接）',
  'the reconstruction scene rendered by Cycles': '用 Cycles 渲染重建场景',
  'human review, parity checks on geometry and ID maps': '人工审阅、几何与 ID 图的对齐校验',
  'Why it matters.': '为什么重要。',
  'Geometry and camera conventions are shared by all three, so silhouettes and ID maps agree. Lighting does not, so image differences are never attributed to material changes unless the evaluation tool says which path produced each image.':
    '三者的几何与相机约定相同，所以轮廓与 ID 图一致；光照不同，所以除非评价工具说明某张图出自哪条路径，图像差异永远不会被归因于材质变化。',
  'The return protocol': '返回协议',
  'Every response is a plain JSON-safe dict. Three verdicts are reported separately, because “the call succeeded” is not “the edit looks right”:':
    '每个响应都是普通、可 JSON 化的字典。三种判定分开报告，因为“调用成功”不等于“改得对”：',
  Field: '字段',
  Means: '含义',
  'Who sets it': '由谁设置',
  'the operation ran without error': '操作无错误地执行了',
  infrastructure: '框架层',
  'the outcome passed the checks that ran (null when none ran)': '结果通过了已运行的检查（未运行时为 null）',
  'verification function': '验证函数',
  'the change is committed to state': '修改已提交到状态',
  transaction: '事务',
  'monotonic counter of committed state': '已提交状态的单调计数器',
  session: '会话',
  'files the tool produced, with paths': '工具产出的文件及路径',
  tool: '工具',
  'Edits are transactions': '编辑即事务',
  'Every mutating tool snapshots only the fields it touches, applies the change, and commits through the action log. Undo restores the snapshot — it never re-runs the action, so a random operation is undone exactly.':
    '每个修改类工具只快照它触及的字段，应用修改，再通过操作日志提交。撤销是还原快照，而不是重跑操作，所以哪怕是不确定的操作也能精确撤销。',
  'execute → verify → commit / roll back': '执行 → 验证 → 提交 / 回滚',
  'execute_action() wraps that cycle: run a tool with a verification callback; a failed check rolls the change back and returns accepted: false.':
    'execute_action() 封装了这个循环：带验证回调运行工具；检查失败就回滚，并返回 accepted: false。',
  'Finding things': '从哪里开始看',
  'Four packages are used everywhere; they are worth a skim before writing an agent loop:':
    '有四个包处处在用，写 Agent 循环之前值得先扫一眼：',
  '— the raw arrays plus typed accessors (.albedo, .material, .bounds()).': '——原始数组，加上类型化访问器（.albedo、.material、.bounds()）。',
  '— the envelope above and the error types.': '——上面的返回信封与错误类型。',
  '— the bounded frame cache. Lower frame_cache on memory-tight machines.': '——有界帧缓存。内存紧张时调小 frame_cache。',
  '— the two label spaces (component / material) and their confidence.': '——两套标签空间（组件 / 材质）及其置信度。',
  'Where each layer ends': '各层的边界',
  'The remaining {n} chapters follow the plan ID ranges in order, then the tool reference lists all {n2} tools alphabetically by layer and group.':
    '余下的 {n} 章按清单 ID 顺序展开，之后工具参考按层与分组列出全部 {n2} 个工具。',

  // ------------------------------------------------------------------ concepts --
  'The six ideas that show up in every tool signature. Once these are clear, the API reads like plain sentences.':
    '每个工具签名里都会出现的六个概念。理解它们之后，API 读起来就像普通句子。',
  'A gaussian is not a vertex': '高斯不是顶点',
  'A gaussian carries position, rotation quaternion, per-axis scale, opacity and spherical harmonics; 2DGS adds a disk normal and tangent frame. GSBlender keeps those raw arrays but exposes semantic accessors — .albedo, .roughness, .metallic, .normal — plus provenance in metadata.':
    '一个高斯带有位置、旋转四元数、逐轴尺度、不透明度与球谐系数；2DGS 还额外有圆盘法线与切平面。GSBlender 保留这些原始数组，同时提供语义访问器——.albedo、.roughness、.metallic、.normal——并在 metadata 中记录来源。',
  'Component vs material regions': '组件区域与材质区域',
  'Two label spaces, deliberately separate. A kettle handle is a component; its metal band and plastic grip are material regions. A part may contain several material zones and several parts may share one material.':
    '两套标签空间，刻意分开。水壶的把手是一个组件；它的金属箍和塑料握把是材质区域。一个零件可以包含多个材质分区，多个零件也可以共用一种材质。',
  Concept: '概念',
  Answers: '回答',
  Example: '示例',
  Component: '组件',
  '“which part is this?”': '“这是哪个零件？”',
  Material: '材质',
  '“what surface is this?”': '“这是什么表面？”',
  Confidence: '置信度',
  '“how sure are we?”': '“有多确定？”',
  'multi-view vote fraction, propagation weight': '多视角投票比例、传播权重',
  Observed: '已观察',
  '“was any of it actually seen?”': '“真的被看到过吗？”',
  'unobserved gaussians get region values by fill': '未观察的高斯通过填充获得区域数值',
  'ID maps are integers': 'ID 图是整数',
  'render_gaussian_id() returns an integer map, not RGB-encoded ids: millions of gaussians stay exact. Pixels ↔ gaussians is therefore a lookup, and every screen-space selection is really a 3D selection through that map.':
    'render_gaussian_id() 返回整数图，而不是 RGB 编码的 ID：百万级高斯依然精确。于是“像素 ↔ 高斯”是一次查表，每个屏幕空间的选择本质上都是经由这张图的三维选择。',
  'One gaussian, several pixels.': '一个高斯，多个像素。',
  'A gaussian covers many pixels, so a single-view mask can leak. Multi-view voting (select_by_screen_mask(..., cameras=…)) weighs each gaussian by how it projects in every view before deciding.':
    '一个高斯覆盖很多像素，单视角掩膜会泄漏。多视角投票（select_by_screen_mask(..., cameras=…)）会先按每个高斯在各视角中的投影加权，再作判断。',
  'Material has a source, not a truth': '材质有来源，而非真值',
  'Reconstructions do not contain PBR. GSBlender initialises albedo from SH DC, derives roughness/metallic heuristically, and lets reconstruction tools overwrite them — always recording the source and a confidence.':
    '重建结果里没有 PBR。GSBlender 用 SH 的 DC 分量初始化 albedo，用启发式推导粗糙度 / 金属度，并允许重建工具覆盖它们——始终记录来源与置信度。',
  'Transactions and exact undo': '事务与精确撤销',
  'Each mutation snapshots the fields it touches. Undo restores the snapshot, so it is exact even for nondeterministic operations (smoothing, propagation).':
    '每次修改都快照所触及的字段。撤销即还原快照，所以即使是不确定的操作（平滑、传播）也能精确撤销。',
  'Verification is a separate verdict': '验证是独立的判定',
  'verified says “the outcome passed the checks”; accepted says “committed”. A transaction can succeed, fail verification and roll back — that is the intended behaviour, not an error.':
    'verified 表示“结果通过了检查”；accepted 表示“已提交”。一个事务可以执行成功、验证失败并回滚——这是设计行为，不是错误。',
  'Metric families': '指标分类',
  Family: '类别',
  Needs: '需要',
  Examples: '例子',
  Appearance: '外观',
  'a reference image': '参考图像',
  'PSNR, SSIM, LPIPS, depth / normal agreement': 'PSNR、SSIM、LPIPS、深度 / 法线吻合度',
  'Material accuracy': '材质精度',
  'material ground truth': '材质真值',
  'albedo / roughness / metallic error': 'albedo / 粗糙度 / 金属度误差',
  'Physical consistency': '物理一致性',
  'constraints only': '仅需约束',
  'cross-view stability, specular response, plausibility': '跨视角稳定性、镜面响应、合理性',
  'Read the chapter for which tool returns which family, and what it refuses to claim without GT.':
    '阅读评价章节，了解哪个工具返回哪一类指标，以及没有真值时它拒绝声称什么。',

  // ------------------------------------------------------------------- plugins --
  '3DGS plugins and importers': '3DGS 插件与导入器',
  'GSBlender does not ship its own gaussian importer. It attaches to whatever already gets 3DGS into Blender and speaks the data model that importer produced.':
    'GSBlender 不自带高斯导入器。它附着在已有把 3DGS 带进 Blender 的插件上，并使用该导入器产出的数据模型。',
  'What we expect from an importer': '我们期待导入器提供什么',
  'Two shapes cover almost every add-on in the ecosystem: a mesh proxy with per-vertex data (the common “splat as vertices” trick), or a point cloud / geometry nodes object with custom attributes. GSBlender\'s core reads both through the same bridge.':
    '生态里几乎所有插件都是两种形态：带逐顶点数据的网格代理（常见的“splat 当顶点”做法），或带自定义属性的点云 / 几何节点对象。GSBlender 的核心通过同一个桥接层读取二者。',
  Data: '数据',
  'Typical location': '常见位置',
  'Used by': '用于',
  position: '位置',
  'vertex coordinates, or a position attribute': '顶点坐标，或 position 属性',
  'everything — selection, regions, render': '所有功能——选择、区域、渲染',
  'scale / rotation': '尺度 / 旋转',
  'custom attributes (scale, rot) or geometry nodes': '自定义属性（scale、rot）或几何节点',
  'raster covariance, disk frames': '光栅协方差、圆盘坐标系',
  opacity: '不透明度',
  'alpha FLOAT attribute, or UV-encoded texture': 'alpha 浮点属性，或 UV 编码的贴图',
  'visibility, ID map weights': '可见性、ID 图权重',
  'SH (degree 0–3)': 'SH（0–3 阶）',
  'custom attributes or baked colour': '自定义属性或烘焙颜色',
  'SH view-dependent colour': 'SH 视角相关颜色',
  PBR: 'PBR',
  'baked textures (base colour, ORM, normal)': '烘焙贴图（基础色、ORM、法线）',
  'material reads, physical rendering': '材质读取、物理渲染',
  'The shipped assets are this case.': '仓库自带资产就属于这种情况。',
  'The data/blender/*.blend files store ~3 lazy vertices per gaussian, sharing a UV per sample, with base-colour / metallic-roughness / normal textures baked from a proxy mesh. tools/blender/export_gaussians.py reads that structure and produces a per-sample table the core can load directly.':
    'data/blender/*.blend 中每个高斯约 3 个惰性顶点，共享同一 UV；基础色 / 金属粗糙度 / 法线贴图由代理网格烘焙而来。tools/blender/export_gaussians.py 读取该结构，导出核心可直接加载的逐采样表。',
  'Supported today': '当前支持情况',
  Importer: '导入器',
  Status: '状态',
  Notes: '说明',
  'Vertex-splat mesh (UV-baked material)': '顶点 splat 网格（UV 烘焙材质）',
  native: '原生',
  'the format of the bundled assets; CPU import, Cycles render': '自带资产即此格式；CPU 导入、Cycles 渲染',
  'PLY 3DGS / 2DGS': 'PLY 3DGS / 2DGS',
  'parsed by core/ply_io — no Blender needed': '由 core/ply_io 解析——无需 Blender',
  'Geometry-nodes splat object': '几何节点 splat 对象',
  generic: '通用',
  'read as points + attributes; scale / rotation used when present': '按点 + 属性读取；存在尺度 / 旋转时使用它们',
  'GPU gaussian add-ons (viewport renderer)': 'GPU 高斯插件（视口渲染器）',
  'scene reads and geometry transfer work; viewport look is theirs': '场景读取与几何传递可用；视口观感由插件自己负责',
  'IRGS / 2DGS relighting builds': 'IRGS / 2DGS 重光照构建',
  adapter: '适配',
  'the renderer adapter (PR-19…29) is the extension point': '渲染器适配器（PR-19…29）就是扩展点',
  'Native import: PLY and the derived table': '原生导入：PLY 与派生表',
  'Writing an adapter': '编写适配器',
  'If your importer keeps gaussians somewhere unusual, implement three hooks: a scene read (list_objects), a gaussian extraction returning a GaussianObject, and an optional render call. Then pass the object as blender= when constructing the SDK.':
    '如果你的导入器把高斯放在非常规位置，实现三个钩子即可：场景读取（list_objects）、返回 GaussianObject 的高斯提取，以及可选的渲染调用。然后在构造 SDK 时把该对象作为 blender= 传入。',
  'Scene reads still work': '场景读取依然可用',
  'Scene Understanding tools call optional bridge methods only if present, so a minimal adapter (just gaussian extraction) keeps every other chapter usable.':
    '场景理解工具只在桥接对象实现了对应方法时才调用可选方法，所以一个最小适配器（只做高斯提取）也能让其余章节全部可用。',
  'Coordinate systems': '坐标系',
  'Core uses Z-up world space and a right-handed camera basis (-Z forward, +Y up), the same as Blender.':
    '核心使用 Z 轴朝上的世界坐标系，以及右手系相机基（-Z 朝前、+Y 朝上），与 Blender 一致。',
  'A camera pose is described by position, target and up. The bridge converts it to a matrix directly; never rely on Euler decomposition to reproduce a pose.':
    '相机机位由位置、目标点与上方向描述。桥接层直接把它转成矩阵；不要依赖欧拉角分解来复现机位。',
  'SessionConfig.azimuth_offset rotates imported assets that assume a different azimuth origin.':
    'SessionConfig.azimuth_offset 用于旋转那些假设了不同方位角原点的导入资产。',

  // ------------------------------------------------------------------- blender --
  'Inside Blender the toolkit still owns data and edits; the bridge adds scene reads, Cycles renders at identical poses, and a lossless material write-back.':
    '在 Blender 内部，工具包仍然掌握数据与编辑；桥接层额外提供场景读取、同机位的 Cycles 渲染，以及无损的材质回写。',
  'What the bridge adds': '桥接层提供什么',
  Capability: '能力',
  'Entry point': '入口',
  Why: '原因',
  'Scene reads': '场景读取',
  'scene_bridge.get_scene_info / list / bounds / transform / lighting': 'scene_bridge.get_scene_info / list / bounds / transform / lighting',
  'SU tools answer from the real scene': 'SU 工具基于真实场景作答',
  'Gaussian extraction': '高斯提取',
  'raster, selection and material on the reconstruction': '在重建结果上做光栅、选择与材质',
  'Cycles render': 'Cycles 渲染',
  'human review + parity checks': '人工审阅 + 一致性校验',
  'Material write-back': '材质回写',
  'edits persist on the object as override attributes': '修改以覆盖属性形式保存在对象上',
  Preview: '预览',
  'see the edit as a point cloud without re-baking': '以点云形式查看修改，无需重新烘焙',
  'Parity: same pose, two renderers': '一致性：同一机位，两个渲染器',
  'Toolkit raster turntable. The bridges render Cycles from the same camera matrices, so silhouettes and ID maps agree and image differences can be attributed to lighting or material.':
    '工具包光栅转台。桥接层用同样的相机矩阵渲染 Cycles，因此轮廓与 ID 图一致，图像差异可以归因于光照或材质。',
  'Verification in the repository runs a batch over all bundled assets: Cycles vs raster for three poses each, reporting silhouette IoU and luminance correlation. Geometry lands at IoU ≈ 0.98–0.99 on most assets; see “known limits” below for the two exceptions.':
    '仓库中的验证会对全部自带资产批量执行：每个资产三个机位，对比 Cycles 与光栅结果，报告轮廓 IoU 与亮度相关性。多数资产的几何 IoU ≈ 0.98–0.99；两个例外见下方“已知限制”。',
  'Write-back semantics': '回写语义',
  'Baked textures cannot represent per-gaussian edits without a re-bake, so GSBlender does not pretend they can. Edited values are stored as override attributes (mat_override_albedo / _roughness / _metallic) on the mesh, lossless and undoable.':
    '不重新烘焙，贴图无法表达逐高斯的修改，GSBlender 不会假装可以。修改值以覆盖属性（mat_override_albedo / _roughness / _metallic）存放在网格上，无损且可撤销。',
  'Not a re-bake.': '不是重新烘焙。',
  'Cycles does not sample those override attributes directly; the physical renderer and the point-cloud preview do. A full re-bake is a separate pipeline step.':
    'Cycles 不会直接采样这些覆盖属性；采样它们的是物理渲染器与点云预览。完整重烘焙是独立的流水线步骤。',
  'Known limits': '已知限制',
  Limit: '限制',
  Effect: '影响',
  'What we do': '我们的做法',
  'PLY has no PBR': 'PLY 没有 PBR',
  'material starts from SH DC': '材质从 SH 的 DC 分量起步',
  'sources recorded; estimate / reconstruct tools': '记录来源；提供估计 / 重建工具',
  'Baked textures exceed 1.0': '烘焙贴图数值超过 1.0',
  'some highlights clip': '部分高光被截断',
  'values are clipped on import': '导入时做裁剪',
  'Flat 2DGS disks': '扁平 2DGS 圆盘',
  'slivers tear in a pure covariance raster': '纯协方差光栅下会出现撕裂',
  'resolution-aware isotropic surfels by default': '默认使用分辨率感知的各向同性 surfel',
  'kettle normals are all +Z': 'kettle 的法线全部为 +Z',
  'silhouette slightly wider than Cycles': '轮廓比 Cycles 略宽',
  'documented; normal refit tools available': '已记录；提供法线重拟合工具',
  'Lazy-vertex mesh ≠ unique samples': '惰性顶点网格 ≠ 唯一采样',
  'write-back needs vertex-aligned tables': '回写需要与顶点对齐的表',
  'bridge validates lengths and refuses mismatches': '桥接层校验长度，不匹配则拒绝',
  'Running inside Blender': '在 Blender 中运行',

  // --------------------------------------------------------------------- tools --
  'Every public tool, with required arguments inline and the full parameter list on expand. Deep-link any tool with #tool_name.':
    '全部公开工具：行内给出必填参数，展开可见完整参数表。任何工具都可用 #tool_name 深链接。',
  'All {n}': '全部 {n}',
  'Filter by name, id or description…': '按名称、ID 或描述筛选…',
  'No tool matches “{q}”.': '没有匹配“{q}”的工具。',
  Filter: '筛选',

  // ------------------------------------------------------------- quick start --
  'Where to go next': '接下来去哪',
  'The other three transports': '其余三种接入方式',
  'Every call above is also a tool in the MCP server, the HTTP API and the CLI:':
    '上面每个调用同时也是 MCP 服务器、HTTP API 与 CLI 里的工具：',
  'HTTP: same names, same arguments': 'HTTP：同名、同参数',
  '— sessions, the two render paths and the return protocol.': '——会话、两条渲染路径与返回协议。',
  '— smoothing that respects seams, reconstructions and confidence.': '——尊重接缝、重建与置信度的平滑。',
  '— Cycles renders that match the raster poses.': '——与光栅机位一致的 Cycles 渲染。',
  'A region across an edit, a deletion and a compaction: the row order changes, the ids do not (3000 of 3000 kept).':
    '同一区域经历材质编辑、删除与压缩：行号完全变了，稳定 id 没有变（3000/3000 全部保留）。',
  'Close-up: the 6 nearest gaussians in space include 6 across the gap (red); the 6 surface neighbours (green) stay on the same sheet, and the geodesic distance confirms it.':
    '近景：空间上最近的 6 个高斯都跨过了间隙（红色）；表面邻居（绿色）留在同一张面上，测地距离也印证了这一点。',
  'Changing metallic and roughness on one band: the two changed panels and the pixels that moved, with nothing else touched.':
    '只改一条带上的金属度与粗糙度：上方是改动前后，下方是真正发生变化的像素，其余位置没有被碰到。',
  'The declared scope in blue; after the edit only that scope changed, while a whole-asset edit was refused by the size cap.':
    '蓝色是声明的操作范围；编辑后只有这个范围变了，整资产范围的改动被影响占比上限拒绝。',
  'One view observes about a fifth of the surface; the suggested next view raises it to 22% at a lower uncertainty.':
    '一次视角只观察到约五分之一的表面；推荐的下一视角把它提升到 22%，同时降低了不确定性。',
  'The same asset, grounded by a 3D point (surface-grown patch), a pixel and a 2D box on the camera.':
    '同一资产分别用三维点（沿表面生长的邻域）、像素与相机上的二维包围盒定位。',
  'Four BRDF states of one surface: the highlight moves with the light, widens with roughness and shrinks on a dielectric. Each difference is what the diagnosis measures.':
    '同一表面的四种 BRDF 状态：高光随光源移动、随粗糙度变宽、在电介质上变小——这些差异正是诊断所测量的内容。',
  'The imported reconstruction, the same asset after an edit, and the asset after export to PLY and re-import.':
    '导入的重建资产、编辑后的同一资产，以及导出为 PLY 再重新导入后的资产。',
  'What it can do, shown on a real asset':
    '它能做什么：直接在真实资产上展示',
  'Not a feature list: each picture is the output of the tools on a reconstruction from data/, before and after an edit where that is the point.':
    '这不是功能列表：每张图都是工具在 data/ 中真实重建资产上的输出，凡是以“改动”为重点的都给出了前后对比。',
  'Select by what you say, point at or frame':
    '用一句话、一个点或一个框选中它想选的部位',
  'Text, a 3D point, a pixel or a 2D box all resolve to the same region, so an agent never has to hand-pick indices.':
    '文本、三维点、像素或相机上的二维框，最终都落到同一个区域，Agent 不需要手工挑索引。',
  'Edit material, then see exactly what changed':
    '改材质，然后精确看到改了什么',
  'Albedo, roughness and metallic on one band; the diff shows which pixels moved and that nothing outside the region did.':
    '在一条带上改 albedo、粗糙度与金属度；差异图给出哪些像素发生变化，并证明区域之外没有被碰到。',
  'Render a physically based material response':
    '渲染物理正确的材质响应',
  'Metallic-GGX BRDF with environment lighting: the highlight follows the light, widens with roughness and shrinks on a dielectric.':
    '带环境光的 Metallic-GGX BRDF：高光随光源移动、随粗糙度变宽、在电介质上变小。',
  'Constrain an edit to a declared scope':
    '把编辑约束在声明的范围内',
  'Protected regions, parameter ranges and a size cap: a whole-asset edit is refused, the scoped one is applied and verified.':
    '保护区域、参数范围与影响上限：整资产的改动被拒绝，范围内的一次被应用并复查。',
  'Keep regions through edits, deletions and compaction':
    '编辑、删除与压缩之后，区域依然指向同一块表面',
  'Row order changes on every structural edit; stable ids do not, so a named handle still names the same surface afterwards.':
    '每次结构性编辑都会改变行号，稳定 id 不会；所以叫“把手”的区域事后仍然指向同一块表面。',
  'Know which surface is which, not just what is near':
    '知道哪块是哪块表面，而不只是谁离得近',
  'Surface adjacency, components, paths and geodesic distance; neighbours across a gap are rejected instead of bridged.':
    '表面邻接、连通分量、路径与测地距离；跨过间隙的邻居会被拒绝，而不是被桥接。',
  'Decide where to look next':
    '自己决定下一步该看哪里',
  'Uncertainty per gaussian and a suggested next view: one view observes ~19% of the surface, a second raises it to ~26%.':
    '逐高斯的不确定性与建议的下一视角：一次视角只观察到约 19% 的表面，第二次提升到约 26%。',
  'Move the asset between tools without losing it':
    '换工具时资产不丢信息',
  'PLY, SPLAT and NPZ with a versioned spec; export, re-import and the edit — material and regions — survive the round trip.':
    'PLY、SPLAT、NPZ 以及版本化的 spec；导出再导入后，材质与区域的改动都还在。',
  'The same asset selected four ways: by point, by pixel, by a 2D box, and as loaded':
    '同一个资产用四种方式定位：三维点、像素、相机上的二维框，以及资产本身',
  'One reconstruction, four ways to address it: a point on the surface, a pixel, a 2D box on the camera, and the asset itself.':
    '同一份重建，四种指出位置的方式：表面上的一个点、一个像素、相机上的一个二维框，以及资产本身。',
}

/**
 * Tool descriptions are rendered as `t(tool.description)`, so they are indexed
 * by the description text itself: `TOOLS_CN` is keyed by tool name, and
 * `tools.json` supplies the English text each name renders as.
 */
const descCn: Record<string, string> = {}
for (const tool of toolDocs as { name: string; description: string }[]) {
  const cn = TOOLS_CN[tool.name]
  if (cn) descCn[tool.description] = cn
}
Object.assign(zh, descCn)
