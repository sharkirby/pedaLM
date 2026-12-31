"""Layer-0 (L0) Hardware Archetype, Musical Style, and Reference Artist Knowledge Base for Clean-121 LV2 Plugins.

Strictly separated from L1/L2 acoustic measurements so:
  - `include_l0=True` (Production / ModelScope / GearRAG): enables genre, circuit, and artist-anchored retrieval & reasoning.
  - `include_l0=False` (Stage 3 Hammer / Unseen VST3 ablation): cleanly strips all L0 prior while preserving L1 blind-audio prose & L2 knob probing!
"""
from __future__ import annotations

from typing import Dict

# Schema per plugin:
#   archetype: real hardware / circuit inspiration
#   styles:    concise suitable musical genres/roles
#   artists:   iconic reference artists/routes ("" for pure studio utility blocks)
L0_HARDWARE_KB: Dict[str, Dict[str, str]] = {
    # ==================== AMP (19) ====================
    "GxAlembic": {
        "archetype": "Alembic F-2B 经典电子管贝斯前级",
        "styles": "指弹贝斯/爵士贝斯/复古放克/温暖干净贝斯",
        "artists": "Grateful Dead/Phil Lesh/经典复古贝斯路线",
    },
    "GxAmpX": {
        "archetype": "多通道全功能电子管吉他箱头",
        "styles": "流行摇滚/硬摇滚/清音到高增益全能",
        "artists": "现代全能录音室摇滚路线",
    },
    "GxBlueAmp": {
        "archetype": "1950s Fender Princeton / Tweed Champ 风格复古小功率电子管箱头",
        "styles": "复古布鲁斯/清音微破/老摇滚/独立摇滚温暖小箱音色",
        "artists": "Eric Clapton/Keith Richards/复古美式小管箱路线",
    },
    "GxBoobTube": {
        "archetype": "Matsumin ValveCaster 9V低压12AU7电子管过载前级",
        "styles": "复古布鲁斯/车库摇滚/温暖颗粒轻过载推子前级",
        "artists": "Jack White/Black Keys 复古粗粝低压电子管路线",
    },
    "GxBottleRocket": {
        "archetype": "Mesa/Boogie V1 Bottle Rocket 电子管过载前级箱头",
        "styles": "美式摇滚/另类摇滚/厚实中频电子管过载与推动",
        "artists": "Foo Fighters/Pearl Jam 美式电子管过载路线",
    },
    "GxCreamMachine": {
        "archetype": "Hughes & Kettner Cream Machine 电子管前级",
        "styles": "英伦摇滚/硬摇滚/奶油感主音Solo/顺滑过载",
        "artists": "Gary Moore/Eric Johnson 奶油延音主音路线",
    },
    "GxEpic": {
        "archetype": "Epiphone Valve Junior 5W A类单端小功率电子管吉他箱头",
        "styles": "复古布鲁斯/车库摇滚/独立摇滚/小功率甜美推破失真",
        "artists": "Jack White/Dan Auerbach/经典小功率单端管箱路线",
    },
    "GxHotBox": {
        "archetype": "Matchless Hot Box 经典A类电子管前级",
        "styles": "英伦独立/日系摇滚/流行摇滚/清脆高增益过载",
        "artists": "Oasis/Coldplay/日系J-Rock清脆过载路线",
    },
    "GxJcm800Pre": {
        "archetype": "Marshall JCM800 2203 经典英伦高增益前级",
        "styles": "硬摇滚/80年代金属/朋克/中高频穿透主音",
        "artists": "Slash/Zakk Wylde/Kerry King/英伦硬摇路线",
    },
    "GxMetalAmp": {
        "archetype": "高增益美式重金属箱头（自带箱体滚降）",
        "styles": "重金属/激流金属/死亡金属/现代高增益节奏与Solo",
        "artists": "Metallica/Pantera/Megadeth 重金属路线",
    },
    "GxMicroAmp": {
        "archetype": "MXR Micro Amp 透明干净激励前级",
        "styles": "清音推大/爵士/放克/保留原琴动态的前级润色",
        "artists": "John Frusciante/Jack White 透明清音推子路线",
    },
    "GxPlexi": {
        "archetype": "Marshall 1959 Super Lead Plexi 经典英伦管箱",
        "styles": "经典摇滚/硬摇滚/布鲁斯摇滚/动态英伦过载",
        "artists": "Jimi Hendrix/AC/DC/Van Halen/Jimmy Page 路线",
    },
    "GxRedeyeChump": {
        "archetype": "Fender Tweed Champ 单端小功率复古管箱",
        "styles": "复古布鲁斯/老摇滚/低保真温暖压缩过载",
        "artists": "Eric Clapton(Layla)/Billy Gibbons 复古小箱路线",
    },
    "GxSVT": {
        "archetype": "Ampeg SVT 经典电子管电贝斯箱头",
        "styles": "摇滚贝斯/朋克贝斯/放克Slap/厚实低频贝斯",
        "artists": "Geddy Lee/Flea/Duff McKagan 经典摇滚贝斯路线",
    },
    "GxStudioPre": {
        "archetype": "Alembic F-2B 双12AX7复古棚录清音前级（Fender Dual Showman电路）",
        "styles": "复古美式清音/爵士/迷幻摇滚/放克/温暖通透单块平台",
        "artists": "Jerry Garcia/David Gilmour/经典美式清音前级路线",
    },
    "GxSupersonic": {
        "archetype": "Fender Super-Sonic 双面美式电子管箱头",
        "styles": "美式清音/流行/放克/布鲁斯/摇滚/万能底色箱头",
        "artists": "John Mayer/SRV/Nile Rodgers/现代流行全能路线",
    },
    "GxUVox720k": {
        "archetype": "1978 Univox U-720K 日系复古晶体管吉他前级",
        "styles": "复古车库摇滚/70s另类/硬朗清脆清音与粗粝颗粒过载",
        "artists": "70s日系复古摇滚/独立车库路线",
    },
    "GxVBassPreAmp": {
        "archetype": "Vox Foundation / 复古英伦Vox电贝斯前级（自带箱体切换）",
        "styles": "复古摇滚贝斯/英伦摇滚贝斯/指弹与拨片中低频饱满贝斯",
        "artists": "Paul McCartney/John Entwistle 复古英伦贝斯路线",
    },
    "GxVMK2": {
        "archetype": "Vox Conqueror/Defiant 经典复古英伦晶体管箱头",
        "styles": "60s英伦入侵/迷幻摇滚/独立清音/带自带颤音混响",
        "artists": "The Beatles(后期)/The Rolling Stones 复古英伦路线",
    },

    # ==================== CAB (8) ====================
    "GxCabAC30": {
        "archetype": "Vox AC30 2x12 Alnico Blue 开放式箱体",
        "styles": "英伦清音/独立摇滚/放克切音/钟鸣温暖中频",
        "artists": "Brian May/The Edge/Radiohead 英伦钟鸣路线",
    },
    "GxCabBass15": {
        "archetype": "1x15 寸专用厚实低音电贝斯箱体",
        "styles": "所有电贝斯风格/厚重低频下潜/雷鬼与指弹贝斯",
        "artists": "James Jamerson/传统厚底电贝斯路线",
    },
    "GxCabBassman": {
        "archetype": "Fender 4x10 Bassman 复古温暖箱体",
        "styles": "布鲁斯/复古摇滚/暖爵士/电贝斯复古箱声",
        "artists": "SRV/Buddy Guy/经典美式复古路线",
    },
    "GxCabHighGain": {
        "archetype": "现代封闭式 4x12 高增益紧致金属箱体",
        "styles": "重金属/金属核/Djent/紧凑低频不散架节奏",
        "artists": "Slipknot/Gojira/现代重型金属路线",
    },
    "GxCabMarshall": {
        "archetype": "Marshall 1960A 4x12 Celestion 英伦摇滚箱体",
        "styles": "经典摇滚/硬摇滚/英伦朋克/80s金属中频有力",
        "artists": "AC/DC/Slash/Jimi Hendrix 经典英伦箱声路线",
    },
    "GxCabMesa": {
        "archetype": "Mesa Boogie Rectifier 4x12 V30 现代金属箱体",
        "styles": "美式现代金属/新金属/凹中频重型节奏/主音Solo",
        "artists": "Metallica/Dream Theater/Tool 美式金属路线",
    },
    "GxCabTwin": {
        "archetype": "Fender Twin Reverb 2x12 开背明亮清音箱体",
        "styles": "美式清音/冲浪摇滚/放克/爵士/乡村清脆高频",
        "artists": "John Mayer/Dick Dale/Johnny Marr 美式清音路线",
    },
    "GxUltraCab": {
        "archetype": "多维可调通用虚拟箱体与后级共振模拟",
        "styles": "全能通用箱体/可细调箱体尺寸共鸣中频与高频滚降",
        "artists": "通用棚录全风格箱体适配",
    },

    # ==================== COMP (2) & GATE (1) ====================
    "InvadaCompMono": {
        "archetype": "单声道录音室压限压缩器（支持RMS/Peak）",
        "styles": "放克切音/清音延音/指弹贝斯/Slap动态压实",
        "artists": "Nile Rodgers/Cory Wong 紧致放克与录音室动态控制",
    },
    "ZamComp": {
        "archetype": "高精度单声道硬件风格动态压缩器",
        "styles": "贝斯动态锁定/主音延音增强/流行清音颗粒均匀化",
        "artists": "通用棚录精准动态压缩",
    },
    "abGate": {
        "archetype": "快速响应硬切噪声门",
        "styles": "高增益金属/Djent停顿切干/高噪法兹底噪消除",
        "artists": "Periphery/Meshuggah 紧致金属停顿门控",
    },

    # ==================== DRIVE / DISTORTION / FUZZ (42) ====================
    "ChowCentaur": {
        "archetype": "Klon Centaur 金人马经典透明过载单块",
        "styles": "布鲁斯/流行摇滚/轻过载润色/箱头前级推子",
        "artists": "John Mayer/Jeff Beck/Joe Perry 透明金人马路线",
    },
    "CollisionDrive": {
        "archetype": "Horizon Devices Precision Drive 现代金属精准推子",
        "styles": "Djent/现代金属核/极度收紧低频的箱头前级推子",
        "artists": "Misha Mansoor(Periphery) 现代紧致金属推子路线",
    },
    "FatFrog": {
        "archetype": "高增益电子管前级风格重型失真单块",
        "styles": "重金属/硬摇滚/饱满厚重高增益失真",
        "artists": "现代重型摇滚与金属失真路线",
    },
    "Freakclip": {
        "archetype": "实验性非线性削波与延迟融合失真",
        "styles": "实验噪音/工业摇滚/Lo-Fi怪异失真纹理",
        "artists": "Nine Inch Nails/实验噪音吉他路线",
    },
    "GxAxisFace": {
        "archetype": "硅管 Fuzz Face 风格复古法兹单块",
        "styles": "60s-70s迷幻摇滚/经典硬摇/布鲁斯法兹Solo",
        "artists": "Jimi Hendrix(Axis时期)/David Gilmour 路线",
    },
    "GxBooster": {
        "archetype": "高频/低频独立可调纯清音激励推子",
        "styles": "清音增益提升/Solo音量与亮度推动/箱头过载激励",
        "artists": "Brian May/Rory Gallagher 激励推子路线",
    },
    "GxClubDrive": {
        "archetype": "英伦复古中频过载推子单块",
        "styles": "车库摇滚/经典布鲁斯摇滚/颗粒明显的中度过载",
        "artists": "经典俱乐部现场摇滚过载路线",
    },
    "GxEternity": {
        "archetype": "Lovepedal Eternity 顺滑玻璃感过载单块",
        "styles": "布鲁斯/流行/独立摇滚/顺滑动态灵敏过载",
        "artists": "Andy Timmons/现代Boutique精品过载路线",
    },
    "GxFz1b": {
        "archetype": "Maestro FZ-1B 早期复古尖锐蜂鸣法兹",
        "styles": "60s车库摇滚/复古尖锐法兹/老式瘦低频切入感",
        "artists": "The Rolling Stones(Satisfaction) 早期法兹路线",
    },
    "GxFz1s": {
        "archetype": "Maestro FZ-1S 经典复古延音法兹",
        "styles": "60s-70s迷幻摇滚/复古长延音法兹Solo",
        "artists": "60s-70s 经典复古法兹路线",
    },
    "GxGuvnor": {
        "archetype": "Marshall Guv'nor 经典英伦箱头味失真单块",
        "styles": "英伦摇滚/硬摇滚/经典80s-90s流行朋克与主音",
        "artists": "Gary Moore(Still Got The Blues)/英伦失真路线",
    },
    "GxHyperion": {
        "archetype": "Devi Ever Hyperion 极度浓烈现代墙音法兹",
        "styles": "Shoegaze/噪音摇滚/Stoner/Doom毁灭式墙音法兹",
        "artists": "Smashing Pumpkins/My Bloody Valentine 墙音路线",
    },
    "GxKnightFuzz": {
        "archetype": "浓烈低频厚重现代电子管味法兹",
        "styles": "Stoner Rock/Doom Metal/厚实毛绒感法兹节奏",
        "artists": "Queens of the Stone Age/Fu Manchu 厚重法兹路线",
    },
    "GxLiquidDrive": {
        "archetype": "丝滑长延音液体感主音过载单块",
        "styles": "融合爵士/现代主音Solo/顺滑高延音过载",
        "artists": "Allan Holdsworth/Eric Johnson 丝滑主音路线",
    },
    "GxMultiBandDist": {
        "archetype": "五段分频独立可调重型多段失真",
        "styles": "工业金属/现代重型贝斯与吉他分频精密失真",
        "artists": "现代分频高精失真设计",
    },
    "GxSD2Lead": {
        "archetype": "Boss SD-2 Dual Overdrive Lead 通道主音失真",
        "styles": "日系摇滚/流行摇滚/明亮穿透主音Solo过载",
        "artists": "90s另类摇滚与日系主音过载路线",
    },
    "GxSaturator": {
        "archetype": "温暖模拟磁带/电子管谐波饱和激励器",
        "styles": "日系Crunchy过载/贝斯暖颗粒/模拟饱和增厚",
        "artists": "通用模拟饱和与日系颗粒过载路线",
    },
    "GxShakaTube": {
        "archetype": "紧凑中高频电子管过载失真单块",
        "styles": "硬摇滚/朋克/现代摇滚紧实过载",
        "artists": "经典硬摇与现代电子管推子路线",
    },
    "GxSunFace": {
        "archetype": "AnalogMan Sun Face 复古温暖锗管法兹",
        "styles": "布鲁斯摇滚/迷幻摇滚/温暖暗厚可拧音量清音的法兹",
        "artists": "Jimi Hendrix/Eric Johnson/Doyle Bramhall II 路线",
    },
    "GxSuperFuzz": {
        "archetype": "Univox Super-Fuzz 经典复古高八度法兹",
        "styles": "车库摇滚/朋克/Stoner/尖锐带八度泛音法兹",
        "artists": "The Who(Live at Leeds)/Mudhoney/Fu Manchu 路线",
    },
    "GxTimRay": {
        "archetype": "Paul Cochrane Timmy 透明保留原音色过载",
        "styles": "独立摇滚/流行/布鲁斯/双段EQ透明微破推子",
        "artists": "Nashville棚录/现代独立与敬拜音乐透明过载路线",
    },
    "GxToneBender": {
        "archetype": "Sola Sound Tone Bender MkII 英伦经典法兹",
        "styles": "经典英伦摇滚/60s迷幻/高频穿透瘦低频法兹Solo",
        "artists": "Jimmy Page(Led Zeppelin I)/Jeff Beck 路线",
    },
    "GxToneMachine": {
        "archetype": "Foxx Tone Machine 经典复古毛绒八度法兹",
        "styles": "放克摇滚/迷幻/Stoner/厚重带可切换高八度法兹",
        "artists": "Billy Gibbons/Adrian Belew/Beastie Boys 路线",
    },
    "GxTubeDist": {
        "archetype": "柔和电子管前级式自然饱和失真",
        "styles": "布鲁斯/经典摇滚/温暖自然电子管削波",
        "artists": "经典复古电子管微破路线",
    },
    "GxTubeDriver": {
        "archetype": "BK Butler Tube Driver 12AX7 电子管过载单块",
        "styles": "前卫摇滚/史诗主音Solo/温暖厚实顺滑电子管过载",
        "artists": "David Gilmour(Pink Floyd)/Eric Johnson 标志主音路线",
    },
    "GxValveCaster": {
        "archetype": "低压真空管 DIY 温暖砂砾激励过载",
        "styles": "布鲁斯/独立摇滚/带Boost开关的暖饱和单块",
        "artists": "复古暖管味过载路线",
    },
    "GxVintageFuzz": {
        "archetype": "经典复古暖暗毛绒法兹单块",
        "styles": "60s-70s布鲁斯/迷幻/暗厚复古法兹",
        "artists": "经典复古锗管法兹路线",
    },
    "GxVoodooFuzz": {
        "archetype": "Roger Mayer Voodoo-Axe 风格迷幻法兹",
        "styles": "迷幻摇滚/另类摇滚/厚实带共鸣感的现代复古法兹",
        "artists": "Jimi Hendrix(Band of Gypsys) 迷幻法兹路线",
    },
    "GxVoxTonebender": {
        "archetype": "Vox Tone Bender 经典英伦尖亮早期法兹",
        "styles": "60s英伦车库/迷幻/极亮切低频复古法兹",
        "artists": "The Yardbirds/Paul McCartney 早期英伦法兹路线",
    },
    "MetalTone": {
        "archetype": "Boss MT-2 Metal Zone 高增益扫频中频金属失真",
        "styles": "重金属/死亡金属/新金属/极致凹中频与高增益失真",
        "artists": "90s极端金属/瑞典死金(HM-2/MT-2)路线",
    },
    "OpenBigMuff": {
        "archetype": "EHX Big Muff Pi 经典四级晶体管墙音法兹",
        "styles": "Shoegaze/Grunge/前卫摇滚/绵密无限延音墙音法兹",
        "artists": "David Gilmour/Billy Corgan/J Mascis/Jack White 路线",
    },
    "Prefreak": {
        "archetype": "Lo-Fi 模糊暗沉实验过载单块",
        "styles": "Lo-Fi/实验氛围/后摇背景暗噪质感",
        "artists": "实验Lo-Fi与暗氛围路线",
    },
    "SchrammelOJD": {
        "archetype": "Fulltone OCD 经典MOSFET动态摇滚过载（注意默认旁通须开lv2_enabled=1）",
        "styles": "日系摇滚/流行朋克/英美硬摇/动态极佳的厚实过载",
        "artists": "现代摇滚/J-Rock/全能主节奏过载路线",
    },
    "TapTubewarmth": {
        "archetype": "模拟电子管/磁带温暖谐波润色器",
        "styles": "贝斯暖底润色/爵士清音加厚/数字清音去干瘪",
        "artists": "录音室母带与贝斯暖管润色",
    },
    "ZamTube": {
        "archetype": "三段音色栈电子管饱和失真模块",
        "styles": "电子管微破/复古摇滚/贝斯电子管过载",
        "artists": "通用电子管级饱和塑形",
    },
    "dm-DS1": {
        "archetype": "Boss DS-1 经典橙色硬削波失真单块",
        "styles": "Grunge/朋克/经典摇滚/颗粒粗糙明亮的经典失真",
        "artists": "Kurt Cobain(Nirvana)/Steve Vai/Joe Satriani 路线",
    },
    "dm-Fuzz": {
        "archetype": "可调偏置经典暴力法兹单块",
        "styles": "车库摇滚/Stoner/实验撕裂门控法兹",
        "artists": "Jack White/St. Vincent 撕裂法兹路线",
    },
    "dm-Rat": {
        "archetype": "ProCo RAT 经典运放硬削波全能失真单块",
        "styles": "另类摇滚/后朋/日系摇滚/从微破到法兹边缘全覆盖",
        "artists": "Jeff Beck/Radiohead/Dave Grohl/Blur 路线",
    },
    "dm-SD1": {
        "archetype": "Boss SD-1 经典黄色不对称削波过载单块",
        "styles": "硬摇滚/80s金属推前级/日系Crunchy过载/突出中频",
        "artists": "Zakk Wylde/The Edge/日系摇滚推子路线",
    },
    "dm-Shredmaster": {
        "archetype": "Marshall Shredmaster 经典英伦厚重高增益失真",
        "styles": "90s英伦另类/Shoegaze/重型摇滚厚暗失真",
        "artists": "Jonny Greenwood(Radiohead)/My Bloody Valentine 路线",
    },
    "dm-TubeScreamer": {
        "archetype": "Ibanez TS9/TS808 经典绿色中频驼峰过载推子",
        "styles": "布鲁斯/流行摇滚/金属收紧低频推箱头/中频靠前过载",
        "artists": "SRV/John Mayer/Kirk Hammett/Trey Anastasio 路线",
    },
    "paranoia": {
        "archetype": "数字降采样 Bitcrusher 失真摧毁器",
        "styles": "电子工业/8-bit芯片风/实验噪音失真",
        "artists": "实验电子与工业摇滚路线",
    },

    # ==================== EQ / FILTER (11) ====================
    "AutoWah": {
        "archetype": "包络触发自动哇音滤波器",
        "styles": "放克切音/酸爵士/贝斯Slap律动/迷幻自动哇音",
        "artists": "Bootsy Collins/Flea/Jerry Garcia 自动哇音路线",
    },
    "BandPassFilter": {
        "archetype": "精确带通滤波器（电话音/收音机效果）",
        "styles": "Lo-Fi电话音/前奏过滤/特定频段聚焦",
        "artists": "录音室Lo-Fi过滤效果",
    },
    "CapsAutoFilter": {
        "archetype": "多模式动态包络/LFO自动滤波器",
        "styles": "放克律动/电子迷幻/合成器感扫频滤波",
        "artists": "放克与实验迷幻滤波路线",
    },
    "CapsSpice": {
        "archetype": "高低频谐波激励增强器（BBE Sonic Maximizer风格）",
        "styles": "清音通透度增强/低频收紧加厚/现代混音光泽激励",
        "artists": "棚录高低频激励润色",
    },
    "Filta": {
        "archetype": "DJ风格单旋钮高通/低通扫频滤波器",
        "styles": "氛围过渡/Lo-Fi暗音色/电子吉他扫频",
        "artists": "创意滤波与氛围过渡",
    },
    "GxQuack": {
        "archetype": "复古吉他专用包络自动哇音单块（Mutron风格）",
        "styles": "放克切音/蓝调放克/贝斯滑音哇音",
        "artists": "Stevie Wonder/Jerry Garcia/放克哇音路线",
    },
    "HighPassFilter": {
        "archetype": "高通切低滤波器",
        "styles": "切除泥泞超低频/高增益节奏收紧底噪",
        "artists": "",
    },
    "Kuiza": {
        "archetype": "四段音乐性参量均衡单块",
        "styles": "精细雕琢低/低中/高中/高频平衡/贝斯与吉他通用EQ",
        "artists": "",
    },
    "LowPassFilter": {
        "archetype": "低通切高滤波器",
        "styles": "削去高频毛刺/爵士暖暗音色/无箱体高频滚降",
        "artists": "",
    },
    "X42EqMono": {
        "archetype": "专业录音室高精度多段参量均衡器",
        "styles": "棚录精准频率修整/高切低切与中频精细雕塑",
        "artists": "",
    },
    "ZamEQ2": {
        "archetype": "双段参量+搁架硬件风格均衡器",
        "styles": "快速增厚低频/突出中频或压暗刺耳高频",
        "artists": "",
    },

    # ==================== DELAY (10) ====================
    "BollieDelay": {
        "archetype": "带节奏同步与滤波的立体声数字/复古延迟",
        "styles": "流行摇滚/后摇节奏回声/主音Solo空间延展",
        "artists": "The Edge(U2)/现代节奏型延迟路线",
    },
    "CapsScape": {
        "archetype": "带滤波调制与节奏分拍的立体声回声",
        "styles": "迷幻摇滚/后摇/Dub空间律动延迟",
        "artists": "Pink Floyd/迷幻氛围延迟路线",
    },
    "InvadaDelaySum": {
        "archetype": "带LFO调制与污化饱和的双路求和延迟",
        "styles": "复古Lo-Fi回声/迷幻摇曳延迟/厚重模拟感回声",
        "artists": "迷幻与复古模拟延迟路线",
    },
    "Modulay": {
        "archetype": "温暖模拟BBD调制延迟单块（Memory Man风格）",
        "styles": "独立摇滚/梦幻流行/后摇/温暖带合唱起伏的回声",
        "artists": "The Edge/Johnny Marr/Dream Pop 路线",
    },
    "TapReflector": {
        "archetype": "短反射碎片化复古回声处理器",
        "styles": "Slapback复古短回声/乡村摇滚/Lo-Fi空间反射",
        "artists": "Rockabilly/复古短回声路线",
    },
    "TapStereoEcho": {
        "archetype": "经典左右独立Haas/乒乓立体声回声",
        "styles": "宽广立体声主音Solo/流行节奏乒乓回声/80s空间",
        "artists": "80s摇滚/立体声宽广回声路线",
    },
    "avocado": {
        "archetype": "随机切片卡顿实验故障延迟（Glitch）",
        "styles": "实验电子/数学摇滚故障音效/创意采样切片",
        "artists": "Radiohead/实验故障吉他路线",
    },
    "dm-GrainDelay": {
        "archetype": "颗粒合成移调反转氛围延迟（Microcosm/Mood风格）",
        "styles": "后摇/Ambient/实验梦幻音景/闪亮颗粒铺底",
        "artists": "后摇与实验颗粒氛围路线",
    },
    "dm-SpaceEcho": {
        "archetype": "Roland RE-201 Space Echo 经典磁带回声",
        "styles": "复古摇滚/迷幻/Dub/独立流行/温暖磁带饱和延迟",
        "artists": "Radiohead(Jonny Greenwood)/Pink Floyd/Brian Setzer 路线",
    },
    "floaty": {
        "archetype": "磁带抖动变形梦幻飘渺延迟",
        "styles": "Lo-Fi/Dream Pop/迷幻漂浮氛围音景",
        "artists": "Mac DeMarco/Dream Pop 飘渺延迟路线",
    },

    # ==================== REVERB (11) ====================
    "CapsPlateX2": {
        "archetype": "经典双路立体声板式混响（EMT 140风格）",
        "styles": "经典摇滚/主音Solo/棚录清晰致密空间感",
        "artists": "Pink Floyd/经典棚录板式混响路线",
    },
    "DragonflyER": {
        "archetype": "早期反射自然房间临场感混响",
        "styles": "放克/爵士/贴脸自然空间/不拖尾音的真实箱房感",
        "artists": "现代录音室干爽自然房间感",
    },
    "DragonflyHall": {
        "archetype": "宽广华丽音乐厅大厅混响",
        "styles": "后摇/氛围吉他/史诗Solo/教堂感宏大空间",
        "artists": "Explosions in the Sky/Sigur Ros 宏大氛围路线",
    },
    "DragonflyPlate": {
        "archetype": "明亮致密经典金属板式混响",
        "styles": "流行/放克/布鲁斯/摇滚全能清晰不浑浊混响",
        "artists": "John Mayer/现代棚录清晰板式路线",
    },
    "DragonflyRoom": {
        "archetype": "温暖自然中小房间混响",
        "styles": "布鲁斯/爵士/独立摇滚/自然包裹感日常混响",
        "artists": "通用自然房间空间感",
    },
    "Freaktail": {
        "archetype": "怪异调制长尾实验氛围混响",
        "styles": "Shoegaze/暗黑氛围/实验迷幻长尾音墙",
        "artists": "实验暗氛围音景路线",
    },
    "MVerb": {
        "archetype": "经典Dattorro算法丝滑音乐性混响",
        "styles": "流行抒情/后摇/主音Solo/柔和顺滑无金属声混响",
        "artists": "80s-现代丝滑大厅混响路线",
    },
    "Roomy": {
        "archetype": "轻盈自然小房间与短厅堂混响",
        "styles": "清音节奏/布鲁斯/轻摇滚/清爽不抢戏空间润色",
        "artists": "简洁自然空间润色",
    },
    "Shiroverb": {
        "archetype": "带高八度泛音Shimmer闪光氛围混响",
        "styles": "Ambient/后摇/敬拜音乐/空灵飘渺云端铺底",
        "artists": "Brian Eno/The Edge(U2)/现代氛围Shimmer路线",
    },
    "dm-Reverb": {
        "archetype": "多功能调制与反转空间混响",
        "styles": "Shoegaze反转音墙/流行氛围/独立摇滚空间感",
        "artists": "My Bloody Valentine(反转混响)/现代独立路线",
    },
    "reverb": {
        "archetype": "经典分频可控立体声音乐厅混响（Zita风格）",
        "styles": "爵士/古典感清音/后摇/低中频独立衰减清晰混响",
        "artists": "高质量清晰厅堂混响",
    },

    # ==================== MODULATION / PITCH (17) ====================
    "Capo": {
        "archetype": "实时半音升调移调器（电子变调夹）",
        "styles": "快速升调演奏/高音区清亮质感",
        "artists": "",
    },
    "CapsPhaserII": {
        "archetype": "经典复古模拟多级相位单块（Small Stone/Phase 90风格）",
        "styles": "放克/迷幻摇滚/经典硬摇/顺滑旋转扫频相位",
        "artists": "Van Halen/Pink Floyd/Tame Impala 经典相位路线",
    },
    "CapsWider": {
        "archetype": "立体声声场展宽与声像定位处理器",
        "styles": "立体声清音展宽/双轨感厚实声场",
        "artists": "",
    },
    "CsChorus1": {
        "archetype": "细腻柔和双LFO立体声合唱",
        "styles": "80s流行/爵士清音/Dream Pop/清澈流动合唱",
        "artists": "Andy Summers(The Police)/80s清音合唱路线",
    },
    "CsPhaser1": {
        "archetype": "多级可调经典模拟相位器",
        "styles": "迷幻/放克/70s复古摇滚流动相位感",
        "artists": "70s复古迷幻与放克相位路线",
    },
    "Drop": {
        "archetype": "实时降半音降调器（DigiTech Drop风格）",
        "styles": "降D/降C重金属/现代重型低音调弦无需换琴",
        "artists": "现代重金属降调演奏",
    },
    "GxSlowGear": {
        "archetype": "Boss SG-1 Slow Gear 自动小提琴渐变起音器",
        "styles": "后摇/氛围铺底/抹除拨弦起音的小提琴拉弦感",
        "artists": "Ambient/后摇音量推子渐入路线",
    },
    "Harmonizer2": {
        "archetype": "智能音阶双声部和声移调器",
        "styles": "80s重金属双吉他和声Solo/史诗三度五度和声",
        "artists": "Iron Maiden/Brian May 双吉他和声路线",
    },
    "InvadaPhaserStereo": {
        "archetype": "立体声宽广相位调制器",
        "styles": "迷幻摇滚/氛围/空间旋转立体声相位",
        "artists": "Pink Floyd/Tame Impala 立体声相位路线",
    },
    "MdaDetune": {
        "archetype": "立体声微失谐加厚器（Eventide MicroPitch风格）",
        "styles": "80s硬摇主音加宽/现代清音无明显颤动感立体声加厚",
        "artists": "Van Halen/Steve Lukather 80s微失谐加宽路线",
    },
    "PingPongPan": {
        "archetype": "立体声左右乒乓自动声像摇摆器",
        "styles": "迷幻氛围/电子摇滚/宽广左右摆动节奏声场",
        "artists": "迷幻与电子氛围声像路线",
    },
    "SuperWhammy": {
        "archetype": "DigiTech Whammy 经典大幅弯音移调器",
        "styles": "另类金属/高八度尖啸Solo/前卫摇滚音高特效",
        "artists": "Tom Morello(RATM)/Jack White/Matt Bellamy 路线",
    },
    "TapChorusFlanger": {
        "archetype": "立体声经典合唱与镶边双栖调制器（CE-1/JC-120风格）",
        "styles": "80s清音/放克/爵士/日系City Pop/水波感立体声合唱",
        "artists": "Johnny Marr/Andy Summers/Kurt Cobain/City Pop 路线",
    },
    "TapDoubler": {
        "archetype": "实时双轨人声/吉他叠录加厚模拟器",
        "styles": "单把吉他模拟双轨立体声厚实节奏/主音加宽",
        "artists": "棚录ADT双轨叠录加厚",
    },
    "TapTremolo": {
        "archetype": "经典复古电子管箱头式振幅颤音",
        "styles": "冲浪摇滚/复古布鲁斯/独立摇滚/律动明暗起伏",
        "artists": "The Smiths(How Soon Is Now)/Johnny Marr/复古美式箱头颤音",
    },
    "TripleChorus": {
        "archetype": "三声部浓郁复古模拟立体声合唱（Tri-Chorus风格）",
        "styles": "80s豪华清音/梦幻流行/宽厚浓郁立体声合唱",
        "artists": "80s洛杉矶棚录/Michael Landau 豪华三声部合唱",
    },
    "dm-Octaver": {
        "archetype": "经典模拟八度器（降八度/升八度融合）",
        "styles": "吉他模拟贝斯厚底/放克贝斯合成器感/车库摇滚双音墙",
        "artists": "Royal Blood/Jack White/Jimi Hendrix 八度路线",
    },
}


def format_l0_compact(name: str, include_artists: bool = True) -> str:
    """Compact single-line L0 hardware/style/artist tag for Card-Psycho v2.5 header."""
    m = L0_HARDWARE_KB.get(name)
    if not m:
        return ""
    parts = [m["archetype"]]
    if m.get("styles"):
        parts.append(f"适:{m['styles']}")
    if include_artists and m.get("artists"):
        parts.append(f"似:{m['artists']}")
    return "|".join(parts)
