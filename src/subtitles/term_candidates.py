"""Suggest recurring names from Japanese subtitles with surface rules only: no dictionary, model or download.

A word is offered because of how it is used (speaker label, honorific, place suffix) or because an uncommon
katakana / kanji word keeps coming back. Everything is a suggestion; the caller must let the user confirm it.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from subtitles.zh_style import convert_chinese_variant

_K = "一-鿿々〆ヵヶ"
_FURIGANA_RE = re.compile(r"\([ぁ-ゖァ-ヺー・]+\)")
_LABEL_RE = re.compile(r"^[-－—―‐–]?\s*(?:[（(【]([^（）()【】]{1,12})[）)】]|([^\s：:「」（）()]{1,10})[：:])", re.M)
_SOUND_LABEL_RE = re.compile(r"[音声笑泣歌息鳴の]|^[0-9０-９]|^(?:男|女|少年|少女|生徒|店員|村人|兵士|客)[A-ZＡ-Ｚ0-9０-９]?$")
_KATAKANA_RE = re.compile(r"(?<![ァ-ヺー])[ァ-ヺ][ァ-ヺー]+(?:[・＝][ァ-ヺ][ァ-ヺー]+)*")
_KANJI_RUN_RE = re.compile(f"(?<![{_K}])[{_K}]{{2,4}}(?![{_K}])")
_PLACE_RE = re.compile(
    f"(?<![{_K}])(?:[{_K}]{{2,4}}?|[ァ-ヺ][ァ-ヺー]+)"
    f"(?:町|村|市|県|郡|島|山|川|湖|城|森|谷|学園|学院|高校|神社|王国|帝国|共和国|大陸|地方|街道)(?![{_K}])"
)
_TITLES = "殿下|陛下|先輩|先生|隊長|団長|部長|会長|社長|店長|課長|船長|将軍|閣下|卿|殿|様|君"
# 「行くんだ」「今日ちゃんと」 look like くん / ちゃん after a kanji, so those need a clean right edge.
_KANA_TITLES = r"(?:さん|さま|ちゃん(?!と)|ちん|くん(?=[\s、。，,.!！?？…」』はがをとにもの]|$))"
_EDGE = r"(?:^|[\s、。，,.!！?？…「『])"
_HONORIFIC_RES = (
    re.compile(f"{_EDGE}([{_K}]){_KANA_TITLES}", re.M),
    re.compile(f"(?<![{_K}])([{_K}]{{2,4}}){_KANA_TITLES}", re.M),
    re.compile(f"(?<![{_K}])([{_K}]{{2,4}}?)(?:{_TITLES})(?![{_K}])"),
    re.compile(f"(?<![ァ-ヺー])([ァ-ヺ][ァ-ヺー]+)(?:さん|さま|ちゃん|ちん|くん|{_TITLES})"),
    re.compile(f"{_EDGE}([ぁ-ゖ][ぁ-ゖー]{{1,3}}){_KANA_TITLES}", re.M),
)
_MIXED_NAME_RE = re.compile(f"{_EDGE}([ぁ-ゖ]{{1,3}})([{_K}]{{1,2}})(?:{_KANA_TITLES}|様)", re.M)
_NAME_TAIL = "|".join([_TITLES, "達", "家", "氏", "邸"])
_NUMBER_WORD_RE = re.compile("^(?:何|数|毎|[一二三四五六七八九十百千万]+[年月日時分秒回度人個本匹階番])")
_OKURIGANA = tuple("いうえきくけすせちつてっみむめりるれわ")

_NOT_NAMES = frozenset(
    """
    皆 母 父 兄 姉 弟 妹 奥 娘 嫁 孫 爺 婆 嬢 坊 赤 客 神 王 仏 姫 隣 何 諸 主 若 殿 叔父 叔母 伯父 伯母 祖父 祖母 親父 息子
    許 出 話 返 渡 殺 離 放 逃 貸 通 残 隠 壊 倒 消 旦那 主人 御主人 奥方 勇者 魔王 王子 王女 皇女 皇子 皇帝 皇太子 女王 国王 聖女
    女神 天使 悪魔 神父 師匠 先生 先輩 後輩 校長 教頭 担任 会長 社長 部長 課長 係長 店長 隊長 団長 班長 委員長 村長 町長 市長 館長
    領主 大臣 騎士 貴族 公爵 侯爵 伯爵 子爵 男爵 神官 巫女 職人 店員 客人 医者 患者 生徒 学生 子供 看護師 運転手 警察 刑事 記者
    司会 選手 監督 作者 読者 受付 担当 数学 英語 国語 理科 体育 美術 音楽 保健 女子 男子 市立 県立 私立 公立 中央
    男 女 男性 女性 少年 少女 老人 一同 全員 二人 三人 謎 女の子 男の子 語り 解説 店主 医師 警官 兵士 村人 通行人
    おかあ おとう おにい おねえ おじ おば おじい おばあ おじょう ぼっ みな みんな あか おきゃく おまわり おひめ おう かみ ほとけ
    たく じゅうぶん おつかれ ごちそう おかげ おたがい ごくろう おまち とう かあ にい ねえ じい ばあ じょう よめ おく どちら こちら
    わん にゃん ぶた くま うさぎ 子 人 者 方 私 僕 俺 君
    ママ パパ オバ オジ オッ オカア オトウ マスター ボス シスター プロデューサー マネージャー コーチ ドクター リーダー ナレーション
    ナレーター アナウンス アナウンサー テレビ ラジオ スタッフ
    """.split()
)
# Katakana spellings that are ordinary words in dialogue. Uncommon ones are still offered, unticked.
_COMMON_KATAKANA = frozenset(
    """
    マジ バカ ダメ イヤ ウソ ホント ヤバ ヤバイ ヤツ オレ ボク キミ ウチ アイツ コイツ ソイツ アンタ オマエ テメエ アタシ ワタシ ワシ
    コレ ソレ アレ ドレ ココ ソコ アソコ ドコ ナニ ダレ コト モノ モン ヒト トコ ワケ ハズ ムリ イイ ヨシ ヘン キモ キモイ ウザ ウザイ
    エロ エロい ヒマ ガキ ブス デブ ハゲ アホ クソ クズ ザコ カス ドジ ジジイ ババア オヤジ オッサン オタク メシ ネタ ノリ コツ ツボ
    キレイ カワイイ カッコ カッコイイ ステキ スゴイ サボ サビ ブチギレ ギリギリ イライラ ドキドキ ワクワク ニヤニヤ キラキラ ボロボロ
    フラ イキ フッ フン ハッ アア ウワ エッ オイ ホラ ヘイ バイバイ キリッ テヘッ ケガ ケンカ ヒゲ ハゲ ゴミ フタ ハンコ
    ネコ イヌ ウマ トリ サル クマ ブタ ウシ キツネ タヌキ ウサギ ネズミ カエル ヘビ カラス ハチ アリ クモ サケ マグロ エビ カニ イカ タコ
    リンゴ ミカン ブドウ イチゴ バナナ レモン メロン スイカ トマト キャベツ ニンジン ネギ タマネギ ジャガイモ キノコ バラ サクラ
    ドア ベッド テーブル ソファ カーテン トイレ シャワー タオル バス タクシー トラック バイク エレベーター エスカレーター ビル マンション
    アパート ホテル レストラン カフェ コンビニ スーパー デパート ショップ プール ジム クラブ ホール ステージ ロビー フロア ルーム ホーム
    テレビ ラジオ カメラ ビデオ ゲーム スマホ ケータイ メール ライン ネット サイト アプリ パソコン データ ファイル コピー プリント ボタン
    スイッチ ライト スピーカー マイク レコード ニュース ドラマ アニメ アニソン マンガ ホラー シーン ストーリー タイトル ページ ノート ペン
    メモ カード ポスター チケット プレゼント サイン テスト クラス グループ チーム メンバー リーダー コーチ テニス サッカー バスケ バレー
    ボール ゴール スポーツ ダンス ピアノ ギター コンサート ライブ パーティー イベント デート キス ハグ カップル ラブ ラブラブ ハート
    コーヒー ジュース ビール ワイン ミルク パン ケーキ チョコ クッキー アイス サラダ スープ カレー ラーメン パスタ ピザ ハンバーグ
    ハンバーガー サンドイッチ ステーキ ランチ ディナー デザート メニュー グラス コップ カップ スプーン フォーク ナイフ
    シャツ スカート ズボン スーツ ドレス コート セーター パンツ ブラ ネクタイ ベルト ポケット バッグ カバン メガネ マスク リボン アクセ
    バイト アルバイト サラリーマン オフィス ビジネス プロ アマ ミス チャンス ピンチ トラブル ストレス ショック パニック ルール マナー
    レベル ポイント タイプ サイズ カラー デザイン イメージ センス スタイル ポーズ バランス ペース スピード パワー エネルギー タイミング
    スタート ストップ ゴー オープン クローズ チェック キャンセル セット サービス プラン アイデア テーマ ヒント コントロール コミュニケーション
    インスタント フラット ナンセンス スルー シフト ロッカー リンク トリガー クライマー クロス パス ギブ テイク イコール ギャグ ジョーク
    タイム エリア コース ルート ゾーン マーク キー ベル ロープ ナビ ガイド モデル アイドル ヒーロー ヒロイン ファン マニア ライバル
    パートナー ボス ママ パパ ベビー ペット ドクター ナース シスター アメリカ イギリス フランス ドイツ イタリア ロシア アジア ヨーロッパ
    イケメン ブラック ホワイト レッド ブルー グリーン ピンク ゴールド シルバー オッケー オーケー サンキュー ハロー グッド ナイス ベスト
    ロマンチック クール シンプル スムーズ ハッピー ラッキー ショート ロング ダブル シングル フル ラスト ファースト セカンド
    """.split()
)
_COMMON_KANJI = frozenset(
    """
    本当 自分 大丈夫 仕事 時間 今日 明日 昨日 今夜 今朝 昨夜 今度 今回 前回 次回 毎日 毎朝 毎晩 最近 最初 最後 最高 最低 最悪 最中 途中
    名前 場所 世界 人間 人生 言葉 意味 理由 問題 答案 質問 返事 約束 秘密 記憶 普通 特別 絶対 当然 当時 当分 全部 全然 全員 全力 半分
    一緒 一人 二人 三人 一番 一度 一回 一体 一応 一瞬 一生 一般 一日 一年 何年 何人 何度 何回 何時 何日 何処 何故 何事 何者 十年 百年
    大人 子供 男子 女子 男性 女性 少年 少女 学生 生徒 先生 先輩 後輩 友達 友人 仲間 家族 両親 父親 母親 兄弟 姉妹 恋人 彼女 彼氏 夫婦
    結婚 離婚 恋愛 告白 片思 学校 高校 大学 中学 教室 授業 宿題 勉強 試験 受験 卒業 入学 部活 文化祭 体育祭 生徒会 会長 会議 会社 社長
    部長 社員 店員 店長 客様 電話 携帯 電車 電気 電波 写真 映画 音楽 番組 放送 新聞 雑誌 記事 料理 食事 朝食 昼食 夕食 弁当 風呂 部屋
    玄関 台所 階段 屋上 病院 医者 患者 病気 怪我 薬局 警察 犯人 事件 事故 事情 事実 真実 現実 理想 夢中 用意 準備 用事 用件 予定 予約
    計画 相談 説明 説得 紹介 招待 案内 注意 注文 心配 安心 迷惑 邪魔 我慢 無理 無駄 無事 無視 無敵 無限 失礼 失敗 成功 成長 練習 努力
    期待 希望 絶望 感謝 感動 感情 気分 気持 機嫌 元気 本気 勇気 自信 自由 自立 責任 義務 権利 権力 必要 重要 大切 大事 大変 大体 大量
    簡単 複雑 危険 安全 平和 戦争 戦闘 攻撃 防御 敵軍 味方 勝手 勝負 勝利 敗北 命令 作戦 任務 報告 連絡 連中 状況 状態 様子 態度 関係
    関心 興味 趣味 特技 才能 能力 実力 魔法 魔力 魔術 武器 装備 道具 荷物 書類 資料 情報 証拠 手紙 言語 文字 文句 冗談 嘘吐 誤解 失恋
    人気 有名 美人 可愛 綺麗 素敵 立派 上手 下手 丁寧 親切 正直 正解 間違 似合 手伝 目覚 出会 出来 出来事 出発 到着 帰宅 外出 旅行 散歩
    天気 季節 風景 景色 彗星 地球 地上 地下 空気 太陽 宇宙 自然 動物 植物 海外 外国 国内 都会 田舎 東京 大阪 京都 日本 日本人 日本語
    駅前 道路 信号 交通 運転 避難 爆発 発生 発見 発動 転送 回避 修復 吸収 存在 次元 時代 歴史 伝統 文化 社会 政治 経済 金額 財布 値段
    買物 商品 商売 契約 教会 神様 仏様 皆様 奥様 王様 貴様 俺様 旦那 旦那様 母様 父様 兄様 姉様 主人 御主人 婚約者 婚約 新人 訓練 出動
    誕生日 記念日 日曜日 月曜日 土曜日 春休 夏休 冬休 休日 昼間 夕方 夜中 真夜中 深夜 早朝 午前 午後 年前 年後 時半 分前 秒前 以上 以下
    以外 以前 以降 程度 非常 正常 異常 異様 同様 同時 同士 他人 他国 本人 本物 偽物 実際 結局 結果 原因 影響 効果 目的 目標 目立 肉眼
    身体 体調 体力 頭痛 笑顔 顔色 視線 声優 歌手 演奏 演奏会 天才 馬鹿 変態 変化 変身 変装 反応 反対 賛成 反省 後悔 復讐 復活 誕生 生活
    生命 死体 死者 殺人 自殺 自業自得 接近 最接近 数日 数年 先日 先週 来週 今週 来月 今月 先月 来年 今年 去年 将来 未来 過去 現在 瞬間
    """.split()
)

# Shinjitai that OpenCC's Traditional-to-Simplified step leaves unchanged.
_JP_TO_ZH = str.maketrans(
    "乗亜仏仮伝価倹児両剰剣労勲勧巻呉単噛厳圏囲円図団増圧塁壊壌壱奨粧実寛専対巌巣帯廃広庁弾従徴徳恵悪悩応懐戦戯戻払抜拝挿掲揺捜択撃拠拡摂収効勅晩暦暁曽"
    "桟栄楽様検桜権歓歩歳歴帰毎気汚渉涙浄渇渓満渋沢済浜滝瀬焔焼営犠猟獣畳痩発砕稲頴穂穏粋糸経縁県縦総繋繍縄絵継続繊聡聴粛脳臓挙舎荘薫蔵芸薬処蛍覚覧観訳読変譲豊"
    "弐売頼賛軽転逓遅辺郷酔醸釈舗銭錬鉄鋳鉱関陥険隠雑鶏覇霊顕騒駆験駅髄髪闘鴎塩麺黒黙斉斎歯齢竜亀",
    "乘亚佛假传价俭儿两剩剑劳勋劝卷吴单啮严圈围圆图团增压垒坏壤壹奖妆实宽专对岩巢带废广厅弹从征德惠恶恼应怀战戏户拂拔拜插揭摇搜择击据扩摄收效敕晚历晓曾"
    "栈荣乐样检樱权欢步岁历归每气污涉泪净渴溪满涩泽济滨泷濑焰烧营牺猎兽叠瘦发碎稻颖穗稳粹丝经缘县纵总系绣绳绘继续纤聪听肃脑脏举舍庄薰藏艺药处萤觉览观译读变让丰"
    "贰卖赖赞轻转递迟边乡醉酿释铺钱炼铁铸矿关陷险隐杂鸡霸灵显骚驱验驿髓发斗鸥盐面黑默齐斋齿龄龙龟",
)


def simplify_japanese_kanji(text: str) -> str:
    """Write a Japanese kanji name in Simplified Chinese characters. Kana are left as they are."""
    doubled = re.sub("(.)々", r"\1\1", text)
    return convert_chinese_variant(doubled.translate(_JP_TO_ZH), "简体中文")


def extract_term_candidates(cues: list[dict[str, Any]], *, limit: int = 60) -> list[dict[str, Any]]:
    """Return candidates from `text` (and `translation`, when a cue has one), most name-like first."""
    texts = [_FURIGANA_RE.sub("", str(cue.get("text") or "")) for cue in cues]
    script = "\n".join(texts)
    ordinary = _NOT_NAMES | _COMMON_KATAKANA | _COMMON_KANJI

    names: set[str] = set()
    for match in _LABEL_RE.finditer(script):
        label = (match[1] or match[2]).strip()
        if not _SOUND_LABEL_RE.search(label) and re.fullmatch(f"[{_K}ぁ-ゖァ-ヺー・ 　]{{2,}}|[{_K}]", label):
            names.add(label)
    for pattern in _HONORIFIC_RES:
        names.update(pattern.findall(script))
    # ゆり江さん is a name, でも堀さん is not: 堀 also stands on its own.
    names.update(kana + kanji for kana, kanji in _MIXED_NAME_RE.findall(script) if kana[0] not in "おご" and kanji not in names)
    kinds = {name: "人名" for name in names - ordinary}
    for place in _PLACE_RE.findall(script):
        if not any(place.startswith(word) for word in ordinary if len(word) > 1):
            kinds.setdefault(place, "地名")

    rows = [(name, kind, _count(name, script)) for name, kind in kinds.items()]
    rows = [row for row in rows if row[2] >= 2]
    named = re.compile(f"(?:{'|'.join(re.escape(row[0]) for row in rows)})(?:{_NAME_TAIL})") if rows else None
    katakana = Counter(_KATAKANA_RE.findall(script))
    rows += [
        (word, "片假名词", count)
        for word, count in katakana.items()
        if count >= (2 if len(word) > 2 else 3) and word not in kinds and word not in ordinary
    ]
    kanji = Counter(m[0] for m in _KANJI_RUN_RE.finditer(script) if script[m.end() : m.end() + 1] not in _OKURIGANA)
    rows += [
        (word, "汉字词", count)
        for word, count in kanji.items()
        if count >= 3
        and word not in kinds
        and word not in ordinary
        and not _NUMBER_WORD_RE.match(word)
        and not (named and named.fullmatch(word))
    ]

    order = {"人名": 0, "地名": 1, "片假名词": 2, "汉字词": 3}
    rows.sort(key=lambda row: (order[row[1]], -row[2], row[0]))
    translations = [str(cue.get("translation") or "") for cue in cues]
    return [
        {
            "source": word,
            "kind": kind,
            "count": count,
            # Weak signals are listed but not recommended: an ordinary word may simply be frequent here.
            "likely": kind in ("人名", "地名") or (kind == "片假名词" and count >= 3 and len(word) > 2),
            **_suggest(word, texts, translations),
        }
        for word, kind, count in rows[:limit]
    ]


def _count(name: str, script: str) -> int:
    """Occurrences as a whole word: 京 is not counted inside 京子, but 美世 is inside 美世様."""
    edge = _K if re.search(f"[{_K}]", name) else "ァ-ヺー"
    return len(re.findall(f"(?<![{edge}]){re.escape(name)}(?=(?:{_NAME_TAIL})|[^{edge}]|$)", script))


def _suggest(word: str, texts: list[str], translations: list[str]) -> dict[str, str]:
    """Draft a Chinese name from the existing translation, else from the kanji themselves."""
    hits = [i for i, text in enumerate(texts) if word in _LABEL_RE.sub("", text)] or [
        i for i, text in enumerate(texts) if word in text
    ]
    example = next((i for i in hits if translations[i]), hits[0])
    found = {
        "example": texts[example].replace("\n", " "),
        "example_zh": translations[example].replace("\n", " "),
        "target": "",
        "origin": "",
    }
    plain = simplify_japanese_kanji(word)
    has_kana = bool(re.search("[ぁ-ゖァ-ヺー]", plain))
    replies = list(dict.fromkeys(translations[i] for i in hits if translations[i]))
    if not has_kana and (not replies or any(plain in reply for reply in replies)):
        return {**found, "target": plain, "origin": "已有译文" if replies else "汉字转写"}
    # A transliteration has about one character per kana sound; longer matches drag neighbours along.
    longest = max(3, len(re.sub("[ァィゥェォッャュョー・]", "", word)))
    pieces: Counter[str] = Counter()
    for reply in replies:
        found_here = [
            run[a:b]
            for run in re.findall("[一-鿿·]{2,}", reply)
            for a in range(len(run))
            for b in range(a + 2, min(len(run), a + longest) + 1)
        ]
        pieces.update(dict.fromkeys(found_here).keys())
    distinct, own = set(translations), set(word + plain)
    for piece, support in sorted(
        pieces.items(), key=lambda p: (-p[1], -len(own & set(p[0])), p[0][0] not in own, -len(p[0]))
    ):
        if support < 2 or support * 2 < len(replies):
            break
        if support * 2 > sum(piece in translation for translation in distinct):
            return {**found, "target": piece.strip("·"), "origin": f"已有译文（{support}/{len(replies)} 句一致）"}
    return found if has_kana else {**found, "target": plain, "origin": "汉字转写"}
