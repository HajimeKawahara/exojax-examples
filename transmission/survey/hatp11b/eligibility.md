# HAT-P-11 b の独立トランジット検証

**判定は条件付き。** 2026-12-31 UTC に公開メタデータを照合した。
G395H の別々のトランジットと、各回を独立に再抽出できる入力はそろう。
最大の未確認点は、検証回の情報を使わずに作った推定回の列別深さと、
同じ仕様で採点できる検証回の列別深さを確保できるかである。
既製品の来歴が確認できるまで、独立再抽出を計画の基準にする。
本調査で開封やサーベイへの採択は承認していない。

[WASP-39 b](../wasp39/protocol.md) では同じトランジットのビン平均を推定に用いた。
今回は G2 のビン平均も留保する。G1 を列別に使う N+S と R ≈ 300 にまとめる B+S に
同じ SOSS を加え、G2 のビン内構造に対する予測対数スコアの差を主評価とする。
SOSS は G2 より後の観測なので、独立性はデータの分離によって確保する。

## 観測の対応

時刻は UTC。各行は [STScI の実施記録](https://www.stsci.edu/jwst-program-info/visits/?program=4105)、
[TrExoLiSTS](https://www.stsci.edu/~nnikolov/TrExoLiSTS/JWST/trexolists.html) の
`Transit / Archived` と [MAST](https://mast.stsci.edu/api/v0/_services.html) の
`PUBLIC` な JWST Level 3 親レコードが一致する。全て visit 1。
公開日は親の `t_obs_release` で、個々のファイルの公開時刻には差がある。

|役割と採否案|観測と STScI 記録|MAST visit_id / obsid|visit 開始〜終了|公開日|
|---|---|---|---|---|
|G1 推定に使用予定|[jw04105-o002](https://www.stsci.edu/jwst-program-info/visits/?program=4105)|04105002001 / 233637672|2024-07-13 17:54:46〜07-14 00:42:32|2025-07-14|
|G2 全体を留保|[jw04105-o001](https://www.stsci.edu/jwst-program-info/visits/?program=4105)|04105001001 / 233637652|2024-07-18 15:13:04〜22:00:50|2025-07-22|
|S 両方の広帯域推定に共通|[jw05924-o001](https://www.stsci.edu/jwst-program-info/visits/?program=5924)|05924001001 / 303219604|2025-08-08 18:53:57〜08-09 02:17:28|2025-08-10|
|M 追加解析のみ|[jw02950-o003](https://www.stsci.edu/jwst-program-info/visits/?program=2950)|02950003001 / 232633941|2024-10-29 06:12:38〜14:27:42|2025-10-30|

時間順は **002 → 001**。visit 開始差は 422,298 秒（4.8877083 日）。
TrExoLiSTS の公転周期 4.8878027 日との差は約 8.15 秒。
科学露光の開始差も約 4.88762 日で、観測区間は重ならない。
別々の観測 ID、露光、トランジットの記載と合わせて、連続する別のトランジットと判断した。
開始時刻はトランジット中心時刻を表さない。実際の接触時刻、前後の有効な基線、
黒点通過の有無は未確認。

### 科学露光と分割

以下は MAST の装置別目録の `EXPSTART / EXPEND` を変換したもの。
ターゲット捕捉を含む visit の時刻とは区別した。各科学露光の番号は `00001`。

|役割|装置、光学系、読み出し、groups|検出器|科学露光の開始〜終了|分割数 × 検出器数、各検出器の積分数|
|---|---|---|---|---|
|G1|NIRSpec BOTS / S1600A1 / F290LP / G395H / SUB2048 / NRSRAPID / 3|NRS1、NRS2|07-13 19:25:53.173〜07-14 00:41:26.838|4 × 2、5,218|
|G2|G1 と同じ|NRS1、NRS2|07-18 16:44:03.885〜21:59:43.821|4 × 2、5,218|
|S|NIRISS SOSS / CLEAR / GR700XD / SUBSTRIP96 / NISRAPID / 3|NIS|08-08 20:29:15.866〜08-09 02:13:22.558|5 × 1、2,326|
|M|MIRI LRS / P750L / SLITLESSPRISM / FASTR1 / 9|MIRIMAGE|10-29 07:42:54.950〜14:26:34.993|8 × 1、15,229|

- G の時刻は両検出器を覆う区間。NRS2 の開始は NRS1 に対し G1 で
  −0.256 秒、G2 で +6.527 秒。[STScI の既知の時刻差](https://jwst-docs.stsci.edu/known-issues/nirspec-known-issues/nirspec-bots-known-issues)
  に留意する。積分番号だけで同時刻とせず、後日の承認済み処理で検出器別の時刻系とドリフトを確認する。
- G の `04102` は毎回両検出器とも積分番号 1–1306、1307–2610、
  2611–3914、3915–5218。S の `04102` と M の `04103` も
  [分割番号と積分範囲](https://jwst-pipeline.readthedocs.io/en/stable/jwst/data_products/file_naming.html#segmented-products)
  が 1 から終端まで連続。全29分割で `uncal / rateints / calints / x1dints`
  を各1件確認した。科学用 `calints` は `ENG_QUAL=OK`、`DATAPROB=f`、
  `CAL_VER=3.0.0`、`CRDS_CTX=jwst_1584.pmap`。該当 visit に失敗・再観測の注記はない。
  分割内の欠測、飽和、DQ、利用できる列数は未確認。
- G の WATA と確認露光、S の取得・確認露光には `ENG_QUAL=SUSPECT` がある。
  指向と抽出位置への影響は要確認。S の短い CLEAR 1積分と
  [F277W 10積分](https://jwst-docs.stsci.edu/jwst-near-infrared-imager-and-slitless-spectrograph/niriss-observing-strategies/niriss-soss-recommended-strategies)
  は主時系列から除外。後者は次数混入の点検候補。M の直後の
  `jw02950-o006` は HAT-P-11-BG の背景露光（P750L、10積分）で、追加トランジットには数えない。

## 列別製品と独立性

|調査先|確認できた単位|採否と不足する根拠|
|---|---|---|
|MAST の4件の親レコード|各観測に Level 3 の ASN、POOL、X1DINTS、WHTLT が各1件。G の親は観測ごとに別。|関連付けられた分割別の入力を再抽出に使える。列別深さを直接入力できる根拠はない。|
|[Alderson、Fairman らの Zenodo 配布記録](https://doi.org/10.5281/zenodo.25250821)|[ファイル目録](https://zenodo.org/api/records/25250821/files) に `spectra_and_lightcurves.zip`（2,411,077 bytes）とモデル・推定用の別アーカイブ。DataCite の索引は NIRSpec、G395H、ExoTiC-JEDI、Eureka、exoTEDRF に一致。|[ZIP 内部の目録](https://zenodo.org/api/records/25250821/files/spectra_and_lightcurves.zip/container) は HTTP 403。訪問別・検出器別の粒度、結合処理、抽出ごとの設定は未確認。ZIP 本体は取得せず、全体を留保。|
|[MAST DOI](https://archive.stsci.edu/publishing/doi) と他の公開目録|DataCite で [NIRSpec](https://doi.org/10.17909/fg16-9s80)、[NIRISS/SOSS](https://doi.org/10.17909/8mfe-9j29) に一致。下記の MAST HLSP 名称検索と NASA の書誌目録では該当する JWST 列別製品を確認できず。|データ集合の DOI だけでは独立な抽出を認定できない。CDS TAP は接続タイムアウト。公開製品全体の不存在は主張しない。|

[標準の列定義](https://jwst-pipeline.readthedocs.io/en/stable/jwst/data_products/science_products.html)
では X1DINTS は積分別の抽出スペクトルで、波長、フラックス、フラックス誤差、DQ 等を含む。
[WHTLT](https://jwst-pipeline.readthedocs.io/en/latest/jwst/white_light/description.html)
は波長積分した時系列。これらの定義から列別の深さ、半径比、深さの誤差・共分散、
最終マスクやピクセル境界は得られない。いずれもファイルの中身は見ていない。

両回の NRS1・NRS2 の全4組について、配布者の値を含まない仕様書で
観測 ID と時間順、列番号、波長の両端・単位・座標系、マスクと理由、深さまたは半径比の定義、
誤差分布、共分散か同時サンプル、抽出幅、背景、較正、ビニング段階、白色光フィットの依存関係を確認する。
現状は4組とも未確認。両訪問の結合表や、両方から軌道、周縁減光、恒星汚染、波長補正、
共通モードを推定した個別表は推定にも検証にも使わない。該当する配布ファイル名は未確定。
同じ露光の別抽出、分割、複数の処理レベルは同じ光子を使う。確認できた別抽出は感度試験に限る。

## 独立再抽出の見積もり

MAST の公開ファイルサイズの和を GiB（2³⁰ bytes）で示す。主科学露光だけを対象にした。
表の各列は同じ露光の異なる処理段階を示す。

|対象|UNCAL|RATEINTS|CALINTS|分割別 X1DINTS|
|---|---:|---:|---:|---:|
|G1|3.82|12.74|11.80|2.26|
|G2|3.82|12.74|11.80|2.26|
|S|2.56|8.52|10.46|1.16|
|M|9.56|8.50|10.20|0.78|

G 2回の未較正入力は計 7.65 GiB。G 2回と S の4段階を保持して約84 GiB、
M まで含めると約113 GiB。作業コピーと中間生成物を含めた仮予算をそれぞれ
約170–250 GiB、約230–340 GiB（2〜3倍）とする。参照データ、追加抽出、opacity と
事後サンプルは別枠。今回の実測データ取得量はゼロ。

1. 承認後は訪問別の隔離領域に UNCAL と較正参照版を固定する。既較正入力を使う場合は
   RATEINTS または CALINTS の来歴と補正の重複を点検する。G2 の取得・抽出は開封決定後に限る。
2. 非線形性、飽和、ジャンプ、ランプ、1/f、背景、トレースと時刻を訪問内で処理し、
   NRS1・NRS2 を分離して列別に抽出する。波長解、境界、LSF、除外理由を残す。
3. 外部の軌道事前分布を使い、白色光と分光時系列の不確かさを同時伝播する。
   深さと共分散を保存してから同一の列にビン行列を適用する。
   共分散がなければ、設計誤差に列間相関と共有モードを加え、G1 のみで時間ブロック再標本化、
   対角近似、誤差拡大、相関長変更を検証できる。誤差も再構築できない場合は確証試験を止める。

## 先入観と残る条件

- この調査で HAT-P-11 b の実測値や論文の分子推定結果への偶発的な接触はなかった。
  `cf69e8e` までの `transmission/` のファイル名履歴と既存 MCEG 試行一覧には、
  天体名・4105 の該当解析を示す識別子を見つけていない。既知なのは候補表、割り当て案、
  公開メタデータ、恒星活動の文献の存在と他天体での開発結果。
  旧サーバー、担当者、過去の会話・モデル学習、共同研究者の閲覧歴は未確認。
  開封前に各人の既知情報、閲覧日時、派生物と手法選択への影響を記録する。
  漏洩時は情報源、UTC、範囲と影響を残し、独立性を回復できなければ開発例に変更する。
- [恒星黒点の先行研究](https://doi.org/10.1088/0004-637X/743/1/61) がある。
  2回の間隔は約5日で恒星表面や装置の系統誤差が相関し得る。
  S は G1 の約391日後。黒点被覆率とゼロ点を時期別に扱い、共通大気という仮定を検証する。
  波長ずれ、LSF、検出器間の差が細かい構造に見えるため、事前に決めた変位対照を使う。

## MCEG に残す証拠

[サーベイ](../mceg/studies/survey.yaml) の4判断は保留のまま。
本件の公開目録再照合は独立した非公開の MCEG 0.5.0 試行として保存し、入力と出力の照合に合格した。
この照合は観測を開く許可を与えない。

|判断または登録|確定前に必要な証拠|
|---|---|
|`sample/cohort`|候補表全体の採否と理由、ホスト単位の留保、露光・抽出の依存関係、既知情報とアクセス申告、品質基準。今回は1系の候補のみ。|
|`sampling/estimator`|[草案](protocol.md) の事前分布、ビン・応答・雑音モデル、合成注入と帰無・対照、検出力、独立積分と格子収束、失敗基準、コードと環境の固定。|
|G1、S、M の個別登録|各 visit の入力目録と役割、許可、取得記録、較正版、単位、列境界・マスク、誤差、抽出の版とハッシュ。S は両推定で同一、M は追加解析のみ。|
|G2 の個別登録|隔離と未閲覧の確認、公開 ID、予測用の設計行列と雑音分布、予測サンプル、採点器、対照、停止条件、検証済みの固定記録。事前に G2 の値を読んでハッシュを作らない。|
|`prediction/release`|上記と全体の決定根拠を照合し、アクセス制御、初回記録、単回採点、失敗時の保存を検証する。現在は `--require-decision prediction/release` が終了値1で停止。|
|`feedback/distillation`|別ホストで同一予算の基準法と改善法を比較し、再利用試験と失敗を記録してから判断する。|

次の作業は、値を含まない製品仕様と閲覧歴の確認、合成した2訪問での独立再抽出・採点の検証。
独立性、列別抽出、較正済みの検出力のいずれかを確保できなければ本系を見送り、
[候補表](../candidates.csv) の TOI-270 d の `jw04098-o016` と `jw04098-o017` を同じ基準で照合する。

## 再照合方法

`transmission/survey` から下記を実行し、表示された STScI の各リンクで観測番号、
visit、開始終了、再観測欄を照らし合わせる。[スクリプト](metadata.py) は
[TrExoLiSTS CSV](https://www.stsci.edu/~nnikolov/TrExoLiSTS/JWST/03_trexolists_extended.csv)
と MAST の目録だけを問い合わせ、製品やプレビューの URL はたどらない。

```sh
.venv/bin/python -B -m mceg state mceg/studies/survey.yaml
.venv/bin/python -IB hatp11b/metadata.py
```

追加の照合には以下の問い合わせを使った。公開目録は再処理で変わり得る。
当日の照合出力と非公開ログは Git 管理外の `work/hatp11b/` に保存した。
`metadata.txt` の SHA-256 は
`47ee28fa8fd3cc7732b3e59dd86e39850b2af48ae7e9aa7bb1aeaad4606bf1f3`。

- [DataCite](https://api.datacite.org/dois) で `query=titles.title:("HAT-P-11" OR "HAT-P-11b" OR "HATP11b" OR "HATP11") AND publicationYear:[2024 TO *] AND types.resourceTypeGeneral:Dataset`、
  `fields[dois]=doi,creators,publicationYear,version` を指定。装置・抽出名は
  `query=doi:"10.5281/zenodo.25250821" AND "ExoTiC-JEDI"` のように各語で照合し、
  `fields[dois]=doi` に限定。検索不一致を非提供の証拠にはしない。
  題名の制限を外し `AND (G395H OR NIRSpec OR JWST OR SOSS OR MIRI)` を加えると4件。
  うち `10.5281/zenodo.25250818` は `25250821` の親 DOI（`IsVersionOf` の参照先）。
  観測 ID と visit_id の4文字列だけを OR で指定した Dataset 検索は0件。
- `Mast.Caom.Filtered` の `target_name` に `HAT-P-11`、`HAT-P-11B`、`HAT-P-11-B`、
  `HATP11`、`HATP11B`、`HAT-P-11 B` を指定し、コレクションと装置名を集計。
  [NASA TAP](https://exoplanetarchive.ipac.caltech.edu/TAP/sync) では
  `SELECT DISTINCT facility,instrument,bibcode,spec_type FROM spectra WHERE pl_name='HAT-P-11 b'`
  で書誌項目のみを確認した。
