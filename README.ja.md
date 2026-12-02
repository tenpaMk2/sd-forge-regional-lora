# Regional LoRA for Forge Couple

[English](README.md) | 日本語

![Regional LoRA アイコン](icon.png)

**[Forge Couple](https://github.com/Haoming02/sd-forge-couple) の領域ごとに、違う LoRA を効かせる拡張です。**

Forge Couple は領域ごとにプロンプトを分けられますが、LoRA は画像全体に効いてしまうため、複数キャラの LoRA が混ざります。この拡張では、LoRA タグは書かれた行の領域にだけ効きます。

## 動作要件

- Forge Neo ＋ Forge Couple
- **Anima 系モデルのみ**、txt2img のみ対応


## インストール

```
cd <your-forge-neo-folder>/extensions
git clone https://github.com/tenpaMk2/sd-forge-regional-lora.git sd-forge-regional-lora
```

Forge Neo を再起動してください。txt2img の **Regional LoRA** 欄で **Enable** にチェックを入れるまで OFF です。アンインストールはフォルダーを削除して再起動（Forge Neo のファイルは書き換えません）。

## 使い方

Forge Couple のプロンプトを領域ごとに1行ずつ書き、各行の末尾にその領域の LoRA タグを置きます。

```
1girl, long hair, red dress <lora:character_a:0.8> <lora:my_style:1.0>
1girl, short hair, blue uniform <lora:character_b:0.8> <lora:my_style:1.0>
```

> **LoRA タグは、書かれた行の領域にだけ効きます。すべての行に書けば、全体に効きます。**

割り当ては画像の infotext に記録されます：

```
Regional LoRA: r1=[character_a] r2=[character_b] common=[my_style] by=per_line
```

規則はこれだけです。

- 領域ごとに weight を変えられます（左の行に `<lora:my_style:0.5>`、右の行に `<lora:my_style:1.0>`）
- 同じタグ（名前も weight も同じ）は、何回書いても1回分だけ有効です。強くしたいときはタグを繰り返さず、weight を上げてください
- プロンプトの末尾にまとめて置かれたタグは、最後の領域のものとして扱われます
- 読み込まれているのに、どの行にも書かれていない LoRA は、全体に効きます
- プロンプトの文章は書き換えられません

## API

always-on script `regional lora` として動き、引数は2つだけです：`[enable, region_loras]`（既定は `[false, ""]`）。`region_loras` に領域ごとの LoRA 名を渡すと、行の書き方より優先される明示割り当てになります。設定項目はありません。

```json
"alwayson_scripts": {
  "regional lora": {
    "args": [true, [["character_a"], ["character_b"]]]
  }
}
```

## 制限

- 生成は領域のぶんだけ遅くなります（2領域で約2倍、3領域で約3倍）。VRAM 使用量はほとんど変わりません
- 領域同士が画像上で触れ合う場所（頭が押し付け合っている等）では、特徴が触れることがあります

## よくある勘違い

- **この拡張が無い（または OFF の）とき、LoRA タグはどの行に書いても画像全体に効きます。** Forge Couple は文章を領域ごとに分けますが、LoRA は分けません。この拡張は、その「全体に効く」を「書いた行の領域だけ」に変えるものです
- **Basic モードで背景行（First Line / Last Line）を使っている人へ**：背景行に書いたタグは共通として扱われ、全体に効きます。領域ごとに分けたい LoRA は、背景行ではなく各領域の行に書いてください

## テスト環境

Forge Neo `neo` 5998fb39ea347dfe3a72a8ec88a971e909ed8738 / Forge Couple c7884e81623d7fcbf4c92e3aea14ced8b5b6aa74

## ライセンス

MIT License（`LICENSE` ファイルをご覧ください）
