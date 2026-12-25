# Cơ sở lý thuyết của RCI, Ĉ và κ

Các mệnh đề dưới đây ngắn và dùng công cụ quen thuộc. Vai trò của chúng là nói rõ điều gì được bảo đảm và điều gì không.
Khai triển bậc hai tại một điểm bất kỳ đã có trong WoodFisher ([2004.14340](https://arxiv.org/abs/2004.14340), mục 6.2), nên mệnh đề 1 và 2 không phải đóng góp chính.

## Ký hiệu

- Mỗi nơ-ron $i$ có công tắc $m_i=1-s_i$. $s_i=1$ nghĩa là đóng băng nơ-ron ở mức trung bình $\mu_i$, tức can thiệp $do(a_i=\mu_i)$.
- $p_s$: phân phối đầu ra khi mức bỏ là $s$. $p_0$: model chưa cắt. $z(s)$: logit.
- $\varphi(s)=\mathbb E_x\,\mathrm{KL}(p_0\|p_s)$. $s_S$: vectơ bằng 1 trên tập $S$, bằng 0 ở chỗ khác.
- **Tác động có điều kiện** $C(i|S)=\varphi(s_{S\cup i})-\varphi(s_S)$.
- **Ước lượng** $\hat C(i|S)=\partial_i\varphi(s_S)+\tfrac12\,\mathbb E_x\mathbb E_{y\sim p_{s_S}}[(\partial_i\log p_{s_S}(y))^2]$.

Giả thiết chung: đầu ra khả vi ba lần theo $s$. SiLU, softmax và RMSNorm thỏa. Với MoE, điều này chỉ đúng khi tập expert được chọn không đổi.

## 1. Bậc một chứa toàn bộ tương tác với các nơ-ron đã bỏ

$$\partial_i\varphi(s_S)=\int_0^1\sum_{j\in S}\partial^2_{ij}\varphi(t\,s_S)\,dt .$$

*Chứng minh.* Đặt $g(t)=\partial_i\varphi(t\,s_S)$. $\varphi\ge0$ và $\varphi(0)=0$, nên $s=0$ là cực tiểu của $\varphi$ (hàm xác định trên lân cận của 0) và $g(0)=0$.
Vậy $g(1)=\int_0^1g'(t)\,dt$, với $g'(t)=\sum_{j\in S}\partial^2_{ij}\varphi(t\,s_S)$. ∎

*Hệ quả.* Trên model nguyên vẹn bậc một bằng 0: điểm KL bậc một chấm lúc đầu không nói được gì. Sau khi đã bỏ $S$, nó cộng đủ tác động cặp giữa $i$ và mọi nơ-ron trong $S$.
Đó là lý do phải chấm lại sau mỗi vòng cắt.

## 2. Sai số của ước lượng

$$|C(i|S)-\hat C(i|S)|\le\tfrac16\sup_{u\in[0,1]}|\partial_i^3\varphi(s_S+u e_i)|+\tfrac12\,\mathbb E_x\big[\|p_{s_S}-p_0\|_1\,\|\partial_i^2z(s_S)\|_\infty\big].$$

*Chứng minh.* Taylor theo $s_i$: $C=\partial_i\varphi+\tfrac12\partial_i^2\varphi+R$, $|R|\le\tfrac16\sup|\partial_i^3\varphi|$.
Với $\ell(z)=\mathrm{KL}(p_0\|\mathrm{softmax}(z))$ ta có $\nabla\ell=p-p_0$, $\nabla^2\ell=\mathrm{diag}(p)-pp^\top$. Quy tắc dây chuyền:
$$\partial_i^2\varphi=\mathbb E_x[\partial_iz^\top(\mathrm{diag}(p)-pp^\top)\partial_iz]+\mathbb E_x[(p-p_0)^\top\partial_i^2z].$$
Số hạng đầu là phương sai của $\partial_iz_y$ khi $y\sim p$, bằng $\mathbb E_y[(\partial_i\log p(y))^2]$ vì $\partial_i\log p(y)=\partial_iz_y-\mathbb E_{p}\partial_iz$.
Số hạng sau bị chặn bởi Hölder. ∎

*Giới hạn.* Cận này lớn dần khi model hỏng nặng ($\|p_{s_S}-p_0\|_1$ tăng) và nó chỉ nói về một nơ-ron mỗi lần. Cộng điểm cho cả nhóm bỏ qua tương tác trong nhóm. Vì vậy phải thử bằng thực nghiệm (bước 2a).
Khi chấm nhiều token, chuỗi token cho trước nên $\varphi$ là tổng KL từng token; tổng bình phương dùng tổng log-xác suất các token lấy mẫu độc lập, kỳ vọng của các số hạng chéo bằng 0.

## 3. Điểm từng nơ-ron trên model nguyên vẹn có thể bỏ sót cả một bộ phận

Tồn tại mạng có $C(1|\varnothing)=C(2|\varnothing)=0$ nhưng $C(\{1,2\}|\varnothing)>0$.

*Chứng minh.* Một đầu ra hai lớp với logit $z=\beta\,(1-s_1s_2)$ cho lớp 1 và 0 cho lớp 2, $\beta>0$. Bỏ riêng 1 hoặc 2 thì $z$ không đổi. Bỏ cả hai thì $z=0$ và KL dương. ∎

Cắt dần xử lý được: sau khi bỏ nơ-ron 1, $C(2|\{1\})>0$.

## 4. Chỉ số theo câu hỏi

Với câu có $1/c$ lựa chọn, coi model hỏng là đoán đều. $O$ = "đúng khi chỉ còn K", $W$ = "đúng khi bỏ K".

**(a)** Nếu $\Pr(O=1)=\sigma+(1-\sigma)c$ ($\sigma$: xác suất thật sự làm được, còn lại là đoán) thì $\mathbb E\frac{O-c}{1-c}=\sigma$. Tương tự, nếu $\Pr(W=1)=1-\nu+\nu c$ thì $\mathbb E\frac{1-W}{1-c}=\nu$.
Nếu hai lần đoán độc lập khi biết trạng thái thật của câu, thì $\mathbb E\frac{(O-c)(1-W)}{(1-c)^2}=\Pr(\text{đủ và cần trên cùng câu})$.

*Chứng minh.* Hai ý đầu thế trực tiếp. Ý sau: biết trạng thái $(o,n)\in\{0,1\}^2$ của câu, kỳ vọng của hai thừa số lần lượt là $o$ và $n$; độc lập thì tích có kỳ vọng $on$. ∎

**(b)** Giả thiết "đoán đều, độc lập" có thể sai: một model hỏng luôn trả lời "yes", model kia luôn "no" thì trên câu hai lựa chọn tích ở (a) bằng 1 giả.
Với xác suất thật, cận Fréchet cho $\Pr(\text{đủ và cần})\le\min(\mathrm{Suf},\mathrm{Nec})$. Vì vậy $G=\min(\mathrm{PNS},\mathrm{Suf},\mathrm{Nec})$ không làm đổi giá trị đúng ở (a) và loại trường hợp giả này:
nếu đáp án cân bằng, model luôn "yes" có $\mathrm{Suf}=0$. ∎

## 5. Vì sao không cần hiệu chỉnh nhiều phép thử

Tuyên bố "có lõi" khi *mọi* kỹ năng $t$ có cận dưới mức $\alpha$ lớn hơn 0. Xác suất tuyên bố sai không quá $\alpha$.

*Chứng minh.* Nếu tuyên bố là sai thì có $t^*$ với hiệu ứng thật $\le0$. Tuyên bố đòi phép thử của $t^*$ bác bỏ, và xác suất đó $\le\alpha$. ∎
(Đây là phép thử giao-hợp quen thuộc. Ở đây $\alpha$ là mức gần đúng của bootstrap. Ngẫu nhiên đến từ câu hỏi và tập ngẫu nhiên; một lần chọn K và một model là cố định.)

## 6. Mạng không có phần dùng chung thì RCI không dương

Giả sử với một kỹ năng $t$, tập $K_{-t}$ chọn khi giấu $t$ không chứa nơ-ron nào ảnh hưởng tới $t$. Khi đó $\mathrm{Nec}_t(K_{-t})=0$ nên $G_t(K_{-t})\le0$. Nếu thêm $G_t(R)\ge0$ tính trung bình trên các tập ngẫu nhiên thì $\mathrm{RCI}\le0$.

*Chứng minh.* Bỏ $K_{-t}$ không đổi câu trả lời nào của $t$, nên $W=1$ trên mọi câu model gốc làm đúng. ∎

Chiều ngược lại **không đúng**: RCI ≤ 0 có thể do cách tìm K kém, không phải do model không có lõi. Trên mạng nhỏ, κ lấy `min` bỏ sót lõi thật ở 7/10 seed (seed 10–19; ở seed 20–29 là 4/10) dù chỉ số nhận đúng lõi đã cài ở 10/10.

## 7. Vì sao κ không được cộng điểm có dấu

$\hat C(i|S)$ có thể đúng tuyệt đối cho từng nơ-ron mà tổng điểm vẫn sai tùy ý khi bỏ cả nhóm.

*Phản ví dụ.* Đầu ra là phân phối chuẩn phương sai 1, trung bình $\sum_jc_js_j$, nên $\varphi(s)=\tfrac12(\sum_jc_js_j)^2$. Cho $c_0=1$, $S=\{0\}$ và $n$ nơ-ron khác có $c_i=-1$.
Mỗi nơ-ron có $\hat C=C=-1+\tfrac12=-\tfrac12$: bỏ riêng từng cái đều làm model gần bản gốc hơn. Bỏ cả $n$ cái thì $\varphi$ đổi một lượng $\tfrac12(n-1)^2-\tfrac12$. Với $n=10$, tổng điểm là $-5$ còn thực tế là $+40$. ∎

Đây là điều đã xảy ra trên Granite: κ có dấu chọn đúng các nơ-ron "bỏ đi thì có lợi", bỏ cùng lúc 12%, và KL trên chính câu hiệu chỉnh tăng từ 0 lên 85.

**Cách sửa.** Gọi $g_{iq}=\partial_i\varphi_q(s_S)$ là đạo hàm trên câu $q$. Với mọi nhóm $B$:
$$\mathbb E_q\Big|\sum_{i\in B}g_{iq}\Big|\le\sum_{i\in B}\mathbb E_q|g_{iq}| .$$
*Chứng minh.* Bất đẳng thức tam giác trên từng câu. ∎

κ bản cuối dùng $\mathbb E_q|g_{iq}|$ thay cho $\mathbb E_q\,g_{iq}$. Bỏ nhóm có tổng điểm nhỏ nhất là làm nhỏ một cận trên của thay đổi bậc một trên từng câu, nên cái lợi ở câu này không che được cái hại ở câu khác.
Bất đẳng thức **không** chặn phần bậc hai giữa các nơ-ron trong cùng nhóm. Vì vậy vẫn phải bỏ từng ít một và chấm lại. Nó cũng không bảo đảm κ tìm được lõi tốt hơn cách khác; điều đó là câu hỏi thực nghiệm.

## 8. Điều kiện "riêng cho suy luận"

Tuyên bố cuối cùng đòi thêm $G_t(K_{-t})-G_{\text{kiến thức}}(K_{-t})>0$ với mọi $t$, và phép kiểm tra kiến thức cũ không báo động.
Mệnh đề 5 vẫn đúng, vì tuyên bố vẫn là giao của các phép thử; thêm điều kiện chỉ làm tuyên bố hiếm hơn.

Điều kiện này chỉ nói K giữ kỹ năng nhiều hơn giữ **loại kiến thức đã đo**. Nó không chứng minh K là phần suy luận. Trên 10 mạng nhỏ chỉ có phần dùng chung tổng quát, riêng điều kiện này chỉ loại được 3; cả bộ điều kiện loại 9.

## Kiểm tra số

- Đạo hàm của bộ máy so với sai phân trung tâm, 64 bit, đã bỏ 40% nơ-ron: sai số giảm 100 lần khi bước giảm 10 lần (dense 1,6e-3 → 1,6e-5; MoE 9,2e-5 → 9,2e-7). `tests/check_flow.py`
- Ví dụ "luôn yes / luôn no" ở 4(b) và mệnh đề 5: `tests/test_rci.py`
