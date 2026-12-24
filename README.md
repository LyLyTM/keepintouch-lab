# keepintouch-lab

Mô hình đồ chơi **chính xác tuyệt đối** (toàn bộ số là `fractions.Fraction`,
thư viện chuẩn thuần) của khoảng che giấu giữa hai thước đo trong
loco-manipulation humanoid: **giao hàng thành công** và **tái hiện đúng
grasp đã trình diễn**. Lấy cảm hứng từ abstract của arXiv:2612.37691 —
*Keep-In-Touch (KIT): Preserving Task-Critical Contact in Humanoid
Loco-Manipulation Using Generated Human Video* (Hojune Kim, Vishal Subbiah,
Kota Kondo, Evonne Johnson, Timothy Chen, Mac Schwager, nộp 22/12/2026).

> Chỉ đọc abstract. Repo này **không** tái lập hệ thống hay số liệu của tác
> giả (tay retarget đạt tiêu chí proximity/penetration trên 99% hand-frame;
> bài suitcase KIT và OmniRetarget cùng giao hàng 98,1% nhưng tái hiện đúng
> grasp 92,5% so 17,2%; thành công 83,8–92,5% ba bài; trung bình 2,7
> GPU-giờ/policy; PPO cần 10–18 lần số bước mới giao được cả hai vật trong
> extended runs — là khẳng định của tác giả, chưa tái lập). Nó tự định nghĩa
> một mô hình hữu hạn nhỏ mà mọi đại lượng đều tính exact, để soi cơ chế.

## Mô hình

- Sai số đặt tay `e` (ô lưới nguyên) so với điểm grasp trình diễn =
  **bias hệ thống** (phần reconstruction 3D / retargeting để lại) + **nhiễu**
  từng episode (bảng chính: `P(±1)=1/8`, `P(0)=3/4` mỗi tay).
- **Giao hàng**: mọi tay đáp trong bán kính bắt vật `|e|<=2` (vẫn xúc được
  vật). **Đúng grasp**: mọi tay đúng ô trình diễn `e=0`. Giao hàng là thước
  đo yếu hơn một cách nghiêm ngặt; hiệu số là khoảng che giấu.
- Tiêu chí proximity theo frame (`|e|<=1`) là **biên** trên hand-frame;
  grasp là sự kiện **hợp** trên các hand-frame quan trọng.
- Kèm: lệch thời điểm tiếp xúc, tìm lại grasp kiểu khi×ở-đâu, cộng dồn bias
  hai giai đoạn pipeline, bias dùng chung giữa hai vật, DP hiệu chỉnh vòng
  kín trong lúc tiếp cận, ROC ngưỡng tiêu chí và lực thống kê của phép đo.

## Phát hiện chính (số exact, xem `benchmarks/bench.py`)

1. **Giao hàng bão hoà trong khi grasp sụp.** Hai tay, nhiễu `q=1/8`: bias
   `0 → 1/2 → 1` ô, giao hàng đứng yên **100%** cả ba, còn đúng grasp rơi
   **56,25% → 19,14% → 1,56%** và proximity/frame chỉ giảm 100% → 93,75% →
   87,50%. Khoảng che giấu tại bias 1 là **98,44 điểm phần trăm**: một hệ
   "giao hàng hoàn hảo, frame đạt 87,5%" có thể gần như không bao giờ tái
   hiện grasp. Giao hàng chỉ bắt đầu rơi khi bias ≥ 1,5 (87,89%), lúc đó
   grasp đã về 0,39%. Nhiễu rộng hơn (`q=1/4, r=1/16`) hạ trần grasp ngay
   tại bias 0 xuống 14,06% — trần do nhiễu, không do bias.
2. **Tiêu chí frame là biên, grasp là hợp — và bị pha loãng.** Đạt 99% mỗi
   hand-frame thì hợp trên K hand-frame quan trọng còn 92,27% (K=8),
   85,15% (K=16), 52,56% (K=64). Tệ hơn: nếu chỉ 1/10 frame là quan trọng
   và phần còn lại luôn đạt, con số tổng 99% tương thích với tỉ lệ đạt ở
   frame quan trọng chỉ **90%**, hợp K=16 còn **18,53%**; frame quan trọng
   chiếm 1/20 thì tỉ lệ quan trọng suy ra là 80%, hợp còn 2,81%. Báo cáo
   "% hand-frame đạt" mà không tách frame quan trọng là không đủ thông tin.
3. **Lệch thời điểm: giao hàng sống lâu hơn fidelity đúng hệ số cửa sổ.**
   Cửa sổ tiếp xúc dài L, fidelity cần chồng lấp ≥ 3/4: lệch tối đa còn
   fidelity là `L/4` frame, còn giao hàng (chỉ cần chồng lấp ≥ 1) chịu
   được tới `L−1` frame — với L=8 là lệch 2 so 7. Lịch tiếp xúc lệch vừa
   phải giết fidelity trước khi chạm vào giao hàng.
4. **Giám sát tiếp xúc phân rã bài toán tìm lại thành tích khi×ở-đâu.**
   Không giám sát, policy phải tìm lại grasp trong `when×where` ô (16×25 =
   400, kỳ vọng 400 episode, cần 920 episode để 90% tìm thấy). Biết *khi*
   còn 25 ô (57 episode cho 90%), biết *ở đâu* còn 16 ô (36), biết cả hai
   còn 1. Hai vật nối tiếp: kỳ vọng 800 episode so 2. Đây là dạng exact của
   "policy phải tự khám phá lại cách grasp": chi phí nhân theo tích, giám
   sát tiếp xúc chia nó thành từng thừa số.
5. **Bias hai giai đoạn cộng đại số — triệt tiêu hoặc chồng chất, và sửa
   một giai đoạn là chưa đủ.** Grasp (2 tay) theo bias reconstruction ×
   retargeting: `(1,−1)` cho 56,25% ngang `(0,0)` (triệt tiêu), `(1,1)`
   cho **0%** (chồng chất), `(1,0)` cho 1,56%. Hiệu chỉnh nhờ tiếp xúc xoá
   được bias nhưng không xoá nhiễu: sửa cả hai giai đoạn chạm trần nhiễu
   56,25%, sửa một giai đoạn khi cả hai đều lệch vẫn chỉ 1,56%. Pipeline
   nào cũng "đạt" từng giai đoạn vẫn có thể cộng thành grasp bằng 0.
6. **Bias dùng chung phân cực kết quả hai vật mà giao hàng không thấy.**
   Cùng biên bias `{−1:1/4, 0:1/2, 1:1/4}`: giao hàng cả hai vật **100%**
   bất kể bias dùng chung hay độc lập; nhưng đúng grasp cả hai là 28,91%
   (dùng chung) so 19,14% (độc lập), đồng thời *không vật nào* đúng grasp
   cũng cao hơn khi dùng chung (41,41% so 31,64%). Tương quan không đổi
   trung bình biên, nó dồn khối lượng vào hai cực "đúng cả hai / sai cả
   hai" — đánh giá từng vật riêng lẻ không phát hiện được.
7. **Phản hồi tiếp xúc trong lúc tiếp cận cứu grasp nhiều hơn giao hàng.**
   DP exact (trôi `q=1/4`/bước, xuất phát đều ±3): sau 5 bước, mù vòng hở
   grasp 13,98% / giao hàng 64,96%; phản hồi dấu đầy đủ grasp **49,69%** /
   giao hàng 99,97%; phản hồi đúng một nửa số bước grasp 34,85%. Kéo dài
   tiếp cận mù gần như không đổi grasp (14,29% → 12,44% sau 12 bước) trong
   khi giao hàng còn *giảm* (71,43% → 59,42%) — thêm bước không thay được
   tín hiệu tiếp xúc, và trần grasp 50% là do nhiễu trôi mỗi bước.
8. **Ngưỡng tiêu chí lỏng mua tỉ lệ đạt bằng độ chính xác, và thước đo
   giao hàng không có lực phân biệt.** Tại bias 1: tiêu chí `|e|<=1` đạt
   87,50% frame nhưng chỉ **1/7** số frame đạt là đúng ô grasp, và 6/7 số
   frame không đúng ô vẫn qua. Về đánh giá: phân biệt tỉ lệ grasp 9/10 so
   1/5 chỉ cần n=10 trial đã có lực 99,84% (binomial exact), trong khi hai
   hệ có tỉ lệ giao hàng bằng nhau thì mọi phép kiểm trên giao hàng có lực
   đúng bằng cỡ của nó ở mọi n — tăng số trial không cứu được thước đo
   sai. Ước lượng tỉ lệ grasp trong ±5 điểm với độ tin cậy ~96% cần
   n=400 trial (p=1/2).

## Chạy

```bash
python3 -m unittest discover -s tests   # 24 test, đối chiếu brute-force
python3 -m benchmarks.bench             # 8 bảng số exact
```

## English summary

An exact (all-`Fraction`, standard-library-only) toy model of the
concealment gap between *delivery success* and *grasp fidelity* in
humanoid loco-manipulation, inspired only by the abstract of
arXiv:2612.37691 (Keep-In-Touch). Hand placement error is systematic bias
plus per-episode noise; delivery needs every hand within capture radius
`|e|<=2`, grasp fidelity needs the exact demonstrated cell `e=0`.
Findings: delivery stays at 100% while grasp fidelity collapses
56.25% → 1.56% as bias grows to one cell; 99% per-frame proximity is
compatible with 18.53% joint critical-frame success under dilution;
contact timing shifts kill fidelity at `L/4` frames but delivery only at
`L−1`; contact supervision factorises grasp rediscovery from a
when×where product (400 cells, 920 episodes for 90%) into its factors;
stage biases cancel or compound algebraically and correcting one stage
is not enough; shared reconstruction bias polarises two-object outcomes
invisibly to delivery; closed-loop contact feedback in an exact approach
DP lifts grasp 13.98% → 49.69% where extra blind steps do nothing; and a
loose proximity criterion passes 87.5% of frames of which only 1/7 are
exact grasps, while identical delivery rates give any delivery-based
test power exactly equal to its size at every sample size.
