# Regional LoRA for Forge Couple

[English](README.md) | 日本語

<img src="icon.png" alt="Regional LoRA アイコン" width="128">

**プロンプトの書き方で割り当てを決める、[Forge Couple](https://github.com/Haoming02/sd-forge-couple) 用の領域別 LoRA 拡張です。**

Forge Couple で2人または3人のキャラクターを生成すると、通常はプロンプト内のすべての LoRA が画像全体に効くため、キャラクター用 LoRA が互いに混ざってしまいます。この拡張は、領域ごとにモデルを実行し、その領域の LoRA だけを通常の強さで効かせ、他の領域の LoRA は 0 にして、Forge Couple の領域マスクで合成することでこの問題を解消します。テキストエンコーダーも領域ごとに実行し直すため、各領域のプロンプトはその領域自身の LoRA だけでエンコードされます。

割り当ての規則は意図的に単純にしてあります。

> **LoRA タグは、それが書かれた行の領域にだけ効きます。すべての行に書かれたタグ、または共通部に書かれたタグは、全体に効きます。**

名前による照合や推測は行いません。書いたとおりに効きます。

**この拡張は既定では無効です。** インストールしただけでは生成結果は変わりません。有効にするには、txt2img タブの Regional LoRA アコーディオンで **Enable** にチェックを入れるか、API で引数 0 に `true` を渡してください。

## 動作要件

- **Forge**（開発とテストは Forge Neo で行いました。テスト済みの正確なリビジョンは末尾に記載しています）
- **Forge Couple** がインストールされていて、**Advanced モードまたは Basic モード**で使っていること
- **Anima 系モデルのみ対応**です。この拡張は Anima の DiT にフックします。他のモデルでは何もしません
- **On-the-fly LoRA が ON であること**：`Diffusion in Low Bits` を `Automatic (fp16 LoRA)` に設定し、モデルを再読み込みしてください。OFF の場合、この拡張は画像の infotext にエラーを記録し（`Regional LoRA: ERROR: ...`）、生成自体は通常どおり続行します

## インストール

1. Forge の `extensions/` フォルダーにこのリポジトリを clone します。

   ```
   cd <your-forge-folder>/extensions
   git clone https://github.com/tenpaMk2/sd-forge-regional-lora.git sd-forge-regional-lora
   ```

2. Forge を再起動します。
3. txt2img タブに **Regional LoRA** アコーディオンが表示されることを確認します。
4. `Diffusion in Low Bits` を `Automatic (fp16 LoRA)` に設定し、モデルを再読み込みします。

アンインストールするには、フォルダーを削除して再起動してください。この拡張は Forge や Forge Couple のファイルを書き換えません。実行時にメモリー上で関数へパッチを当て、終了後に元へ戻します。

## 使い方

### 1. 基本形：各領域の行にタグを書く

Forge Couple のプロンプトで、各領域の行の末尾にその領域の LoRA タグを書きます。画像全体に効かせたい LoRA（画風 LoRA など）は、**すべての行**に書いてください。

```
masterpiece, best quality, 1girl, long hair, red dress, standing in a garden <lora:character_a:0.8> <lora:my_style:1.0>
masterpiece, best quality, 1girl, short hair, blue uniform, standing in a garden <lora:character_b:0.8> <lora:my_style:1.0>
```

この例では、`character_a` は左の領域だけに、`character_b` は右の領域だけに効きます。`my_style` は両方の行に書かれているため、全体に効きます。

注意点：

- タグに書かれた weight はそのまま使われます。
- 複数の行に書かれたタグは、共通 LoRA として1つの割り当てに扱われます。共通 LoRA をすべての行に繰り返して書くのが、この拡張での正しい書き方です。
- これは拡張が有効な場合の動作です。拡張が無効、または未インストールの場合、Forge 本体はタグの重複を取り除かないため、すべての行に書かれた LoRA が複数回効いてしまうことがあります。その場合は、すべてのタグをプロンプト末尾に1回だけまとめる集約形式で書いてください。
- プロンプトの最後にまとめて置かれたタグ群（多くのツールが出力する形式）は最後の行にあるものとして扱われるため、**最後の領域**のタグになります。これは特別扱いではなく、規則どおりの動作です。
- 読み込まれているのに、どの行にも書かれていない LoRA は共通として扱われます。

### 2. 明示形：`region_loras` パラメーターを使う（API / UI）

行ごとにタグを書く代わりに、割り当てを明示的に渡すこともできます。txt2img UI ではアコーディオンの「Region LoRAs」欄、API では `regional lora` always-on script の引数 1 です。

```json
"alwayson_scripts": {
  "regional lora": {
    "args": [true, [["character_a"], ["character_b"]]]
  }
}
```

内側の各リストが、Forge Couple の領域1つに対応します。順番も領域の順番どおりです。各要素には、LoRA 名だけでも、`<lora:name:weight>` 形式のタグでも指定できます。タグ形式で書かれた weight は無視され、プロンプト側のタグの weight が使われます。名前は、プロンプトによって読み込まれた LoRA と完全一致（大文字小文字は区別しない）で照合されます。明示割り当ては、行ごとの形式より優先されます。

### 3. 有効化と無効化

この拡張は**無効**な状態で始まります。領域分割を有効にするには、Regional LoRA アコーディオンで **Enable** にチェックを入れるか、API で引数 0 に `true` を渡してください。チェックを外すと無効になり、拡張は何もしません。

## 割り当ての決まり方

優先順位は次のとおりです。

1. **明示割り当て**：`region_loras` が渡された場合
2. **行ごと割り当て**：上記のように、プロンプトの各行からタグを読む場合

これだけです。LoRA のファイル名から割り当てを推測することは決してありません。

割り当ての単位は**タグ**、つまり LoRA 名と weight の組み合わせです。

- 同じ LoRA でも、行ごとに**違う weight**で書かれていれば、それぞれ別のタグとして扱われます。そのため、各領域にはその行に書かれた weight がそのまま効きます（左の行に `<lora:style:0.5>`、右の行に `<lora:style:1.0>` と書けば、そのとおりに効きます）。
- **まったく同じタグ**（名前も weight も同じ）が複数回書かれた場合（複数行に書かれた場合も、同じ行に2回書かれた場合も）は、書かれた weight で**ちょうど1回だけ**有効になります。Forge 単体では出現回数ぶんパッチが登録されて重ねて効いてしまいますが、この拡張が強さを割り戻します。ある領域で LoRA を強くしたい場合は、タグを2回書くのではなく、タグの weight を上げてください。
- 明示パラメーター `region_loras` はタグではなく LoRA 名で指定します。1つの要素が、その LoRA のすべての weight バリエーションを対象にします。

割り当てが有効な場合、画像の infotext に割り当てが記録されます。例：

```
Regional LoRA: r1=[character_a] r2=[character_b] common=[my_style] by=per_line
```

領域の表示には LoRA のファイル stem が使われます。複数のタグに分かれた LoRA は、`my_style@0.5` のようにタグごとに表示されます。

## スクリプト引数（UI / API）

| # | 名前 | 既定値 | 説明 |
|---|---|---|---|
| 0 | enable | `false` | 領域分割の主スイッチです。有効にするまで拡張は動作しません |
| 1 | region_loras | `""` | 明示的な領域別割り当て（リストまたは JSON 文字列）。空なら行ごとの形式を使います |

引数はこれだけです。他の引数も、設定ページの項目もありません。ネガティブ側の処理は常時領域ごとに実行され、分割は全サンプリングステップを対象とし、テキストエンコーダーは常時領域ごとに分割され、領域の境界にフェザーはかかりません。

## 対象範囲と既知の制限

- Forge Couple の **Advanced モードと Basic モード**に対応します。Forge Couple が無い場合、この拡張は何もしません。Basic モードの領域は Forge Couple の等分タイルです。背景行（First Line / Last Line）を使う場合、その行は共通として扱われ、その行の LoRA タグは全体に効きます。残りの行が、順番どおりの領域になります。
- **Anima 系モデルのみ**対応です。
- 生成コストは、異なる LoRA の組み合わせの数に応じて増えます。目安として、2領域で約2倍、3領域で約3倍です。領域を1つずつ処理するため、VRAM 使用量はほとんど変わりません。
- 領域同士が画像上で物理的に重なったり触れ合ったりする場所（例：2人の頭が押し付け合っている場合）では、キャラクターの特徴が触れることがあります。この拡張が取り除くのは LoRA レベルの混ざりであり、画像レベルの接触ではありません。
- txt2img のみ対応です。ADetailer やインペイントのパスは分割されません。

## テスト環境

- Forge Neo `neo` 5998fb39ea347dfe3a72a8ec88a971e909ed8738
- Forge Couple c7884e81623d7fcbf4c92e3aea14ced8b5b6aa74

## ライセンス

MIT License です。このリポジトリの `LICENSE` ファイルをご覧ください。
