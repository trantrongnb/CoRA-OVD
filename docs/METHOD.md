# CoRA-OVD: Context-Adaptive Prompt Modulation with Auxiliary Region Alignment for Few-Shot Open-Vocabulary Object Detection

## Tên phương pháp đề xuất

**CoRA-OVD: Context-Adaptive Prompt Modulation with Auxiliary Region Alignment for Few-Shot Open-Vocabulary Object Detection**

**Tên tiếng Việt:** *Điều biến prompt thích nghi theo ngữ cảnh với căn chỉnh vùng phụ trợ cho phát hiện đối tượng từ vựng mở ít mẫu*.

CoRA-OVD kết hợp hai ý tưởng:

1. **Low-Rank Prompt Enhancement:** điều chỉnh embedding của prompt theo đặc
   trưng từng ảnh bằng một Transformer decoder hạng thấp.
2. **Region-Level Contrastive Learning:** liên kết token lớp với đặc trưng
   vùng đối tượng và tách token đó khỏi vùng nền.

Tên CoRA-OVD được sử dụng xuyên suốt tài liệu như tên chính thức của phương pháp.

---

## 1. Tóm tắt phương pháp

CoRA-OVD là một phương pháp thích nghi tham số thấp cho open-vocabulary object
detection. Mô hình nền là GroundingDINO với BERT làm text encoder, Swin-T làm
image backbone và Transformer detector thực hiện hợp nhất hai modality.

Toàn bộ GroundingDINO được đóng băng. CoRA-OVD chỉ huấn luyện:

- một Low-Rank Prompt Enhancer có 77.712 tham số;
- một text projection head có 32.896 tham số;
- một image projection head có 32.896 tham số.

Tổng số tham số được tối ưu khi huấn luyện là:

\[
N_{\mathrm{trainable}}
=77\,712+32\,896+32\,896
=143\,504.
\tag{1}
\]

Trong giai đoạn suy luận, hai projection head bị loại bỏ; chỉ Prompt Enhancer
77.712 tham số được giữ lại. Vì thế, contrastive learning cung cấp tín hiệu
giám sát bổ sung trong huấn luyện nhưng không tạo overhead projection tại thời
điểm triển khai.

Đối với RarePlanes, CoRA-OVD sử dụng prompt:

\[
p=\texttt{``plane .''}.
\tag{2}
\]

Ý tưởng chính có thể tóm tắt bởi:

\[
\boxed{
\text{prompt tổng quát}
\xrightarrow{\text{image-conditioned enhancer}}
\text{prompt thích nghi theo ảnh}
\xrightarrow{\text{detection + contrastive supervision}}
\text{phát hiện máy bay}
}
\tag{3}
\]

---

## 2. Phát biểu bài toán

Cho tập dữ liệu đích:

\[
\mathcal D
=
\left\{
\left(
x_i,
\mathcal Y_i
\right)
\right\}_{i=1}^{N},
\tag{4}
\]

trong đó \(x_i\) là ảnh đầu vào và:

\[
\mathcal Y_i
=
\left\{
\left(
\mathbf b_{ij},y_{ij}
\right)
\right\}_{j=1}^{n_i}
\tag{5}
\]

là tập ground-truth object của ảnh \(i\). Mỗi bounding box:

\[
\mathbf b_{ij}
=
\left(
c_x,c_y,w,h
\right)
\in[0,1]^4
\tag{6}
\]

được biểu diễn dưới dạng tâm, chiều rộng và chiều cao đã chuẩn hóa.

Mô hình GroundingDINO tiền huấn luyện được ký hiệu:

\[
\mathcal G_{\bar{\theta}}
=
\mathcal D_{\bar{\theta}_d}
\circ
\left(
\mathcal I_{\bar{\theta}_i},
\mathcal T_{\bar{\theta}_t}
\right),
\tag{7}
\]

với:

- \(\mathcal I_{\bar{\theta}_i}\): image backbone Swin-T;
- \(\mathcal T_{\bar{\theta}_t}\): text encoder BERT;
- \(\mathcal D_{\bar{\theta}_d}\): Transformer detector và detection head;
- dấu gạch ngang trên \(\bar{\theta}\) biểu thị tham số bị đóng băng.

Mục tiêu là học một tập tham số nhỏ:

\[
\theta_{\mathrm{CoRA-OVD}}
=
\left\{
\theta_E,\theta_t^p,\theta_i^p
\right\},
\tag{8}
\]

trong đó \(\theta_E\) là Prompt Enhancer, còn
\(\theta_t^p,\theta_i^p\) là hai projection head của contrastive branch.

---

## 3. Mã hóa prompt và ảnh

### 3.1. Biểu diễn văn bản

BERT mã hóa prompt \(p\) thành chuỗi \(L\) token:

\[
\mathbf X
=
\mathcal T_{\bar{\theta}_t}(p)
\in
\mathbb R^{B\times L\times d},
\qquad
d=256.
\tag{9}
\]

Vì text encoder được đóng băng, \(\mathbf X\) chỉ được tính một lần rồi lưu vào
cache:

\[
\nabla_{\bar{\theta}_t}\mathbf X=0.
\tag{10}
\]

Với prompt `plane .`, tokenizer tạo token lớp tương ứng với từ `plane`. Gọi
\(\mathcal P_c\) là tập vị trí token của lớp \(c\). Trong RarePlanes chỉ có:

\[
c=\texttt{plane}.
\tag{11}
\]

### 3.2. Biểu diễn hình ảnh đa mức

Swin-T trích xuất các feature map đa mức:

\[
\left\{
\mathbf F^{(\ell)}
\right\}_{\ell=1}^{S}
=
\mathcal I_{\bar{\theta}_i}(x).
\tag{12}
\]

Prompt Enhancer nhận hai mức đặc trưng cuối dùng trong source, tương ứng với
P4 và P5 sau khi cộng positional embedding:

\[
\mathbf M^{(4)}
=
\operatorname{Flatten}
\left(
\mathbf F^{(4)}+\mathbf P^{(4)}
\right)
\in\mathbb R^{B\times N_4\times d},
\tag{13}
\]

\[
\mathbf M^{(5)}
=
\operatorname{Flatten}
\left(
\mathbf F^{(5)}+\mathbf P^{(5)}
\right)
\in\mathbb R^{B\times N_5\times d}.
\tag{14}
\]

Hai chuỗi visual token được nối theo chiều không gian:

\[
\mathbf M
=
\left[
\mathbf M^{(4)};
\mathbf M^{(5)}
\right]
\in
\mathbb R^{B\times(N_4+N_5)\times d}.
\tag{15}
\]

Backbone và các input projection đều được tính trong chế độ không gradient:

\[
\nabla_{\bar{\theta}_i}
\mathcal L_{\mathrm{total}}
=0.
\tag{16}
\]

---

## 4. Low-Rank Prompt Enhancer

### 4.1. Tổng quan

Prompt Enhancer là một Transformer decoder layer gồm:

1. low-rank self-attention trên chuỗi text token;
2. low-rank cross-attention từ text đến visual token;
3. bottleneck feed-forward network;
4. ba residual connection và ba LayerNorm.

Text token là query; visual token là key và value. Đầu ra của Enhancer:

\[
\widetilde{\mathbf X}
=
\mathcal E_{\theta_E}
\left(
\mathbf X,\mathbf M
\right)
\in
\mathbb R^{B\times L\times d}
\tag{17}
\]

thay thế embedding văn bản ban đầu trong GroundingDINO detector.

### 4.2. Phép chiếu hạng thấp

Với đầu vào:

\[
\mathbf U\in\mathbb R^{B\times N\times d},
\tag{18}
\]

một linear projection đầy đủ
\(\mathbf W\in\mathbb R^{d\times d}\) được thay bởi hai phép chiếu:

\[
\phi_{\bullet}(\mathbf U)
=
\left(
\mathbf U\mathbf A_{\bullet}
+\mathbf a_{\bullet}
\right)
\mathbf B_{\bullet}
+\mathbf b_{\bullet},
\tag{19}
\]

trong đó:

\[
\mathbf A_{\bullet}\in\mathbb R^{d\times r},
\qquad
\mathbf B_{\bullet}\in\mathbb R^{r\times d},
\qquad
r\ll d.
\tag{20}
\]

Với cấu hình RarePlanes:

\[
d=256,
\qquad
r=16.
\tag{21}
\]

Các phép chiếu query, key, value và output lần lượt là:

\[
\mathbf Q=\phi_q(\mathbf U_q),
\qquad
\mathbf K=\phi_k(\mathbf U_k),
\qquad
\mathbf V=\phi_v(\mathbf U_v),
\tag{22}
\]

\[
\phi_o(\cdot)
=
\left(
(\cdot)\mathbf A_o+\mathbf a_o
\right)
\mathbf B_o+\mathbf b_o.
\tag{23}
\]

Số tham số của một projection hạng thấp, bao gồm bias, là:

\[
N_{\mathrm{proj}}
=dr+r+rd+d
=2dr+r+d.
\tag{24}
\]

Với \(d=256,r=16\):

\[
N_{\mathrm{proj}}
=
2(256)(16)+16+256
=8\,464.
\tag{25}
\]

### 4.3. Low-rank multi-head attention

Embedding dimension được chia thành \(h=8\) head:

\[
d_h=\frac{d}{h}=\frac{256}{8}=32.
\tag{26}
\]

Tại head thứ \(m\):

\[
\mathbf A_m
=
\operatorname{Softmax}
\left(
\frac{
\mathbf Q_m\mathbf K_m^\top
}{
\sqrt{d_h}
}
+\mathbf M_{\mathrm{mask}}
\right),
\tag{27}
\]

trong đó \(\mathbf M_{\mathrm{mask}}\) che các padding token.

Đầu ra head:

\[
\mathbf H_m
=
\mathbf A_m\mathbf V_m.
\tag{28}
\]

Đầu ra multi-head attention:

\[
\operatorname{LRMHA}
\left(
\mathbf U_q,\mathbf U_k,\mathbf U_v
\right)
=
\phi_o
\left(
\operatorname{Concat}
\left[
\mathbf H_1,\ldots,\mathbf H_h
\right]
\right).
\tag{29}
\]

Attention dropout trong implementation là:

\[
p_{\mathrm{drop}}=0.1.
\tag{30}
\]

### 4.4. Text self-attention

Self-attention cho phép các token trong prompt trao đổi thông tin:

\[
\mathbf S
=
\operatorname{LRMHA}
\left(
\mathbf X,\mathbf X,\mathbf X
\right).
\tag{31}
\]

Post-normalization được sử dụng:

\[
\mathbf X_1
=
\operatorname{LN}_1
\left[
\mathbf X
+\operatorname{Dropout}(\mathbf S)
\right].
\tag{32}
\]

### 4.5. Cross-attention text–image

Text feature đóng vai trò query, còn visual feature đóng vai trò key và value:

\[
\mathbf C
=
\operatorname{LRMHA}
\left(
\mathbf X_1,\mathbf M,\mathbf M
\right).
\tag{33}
\]

Residual và normalization:

\[
\mathbf X_2
=
\operatorname{LN}_2
\left[
\mathbf X_1
+\operatorname{Dropout}(\mathbf C)
\right].
\tag{34}
\]

Phép cross-attention này tạo prompt phụ thuộc ảnh:

\[
\widetilde{\mathbf X}(x_a)
\neq
\widetilde{\mathbf X}(x_b)
\quad
\text{khi}
\quad
x_a\neq x_b.
\tag{35}
\]

### 4.6. Bottleneck feed-forward network

FFN sử dụng bottleneck \(r_f=16\):

\[
\operatorname{FFN}(\mathbf X_2)
=
\operatorname{ReLU}
\left(
\mathbf X_2\mathbf W_1+\mathbf b_1
\right)
\mathbf W_2+\mathbf b_2,
\tag{36}
\]

với:

\[
\mathbf W_1\in\mathbb R^{256\times16},
\qquad
\mathbf W_2\in\mathbb R^{16\times256}.
\tag{37}
\]

Đầu ra cuối:

\[
\widetilde{\mathbf X}
=
\operatorname{LN}_3
\left[
\mathbf X_2
+\operatorname{Dropout}
\left(
\operatorname{FFN}(\mathbf X_2)
\right)
\right].
\tag{38}
\]

### 4.7. Số tham số Prompt Enhancer

Mỗi attention block có bốn projection \(q,k,v,o\). Enhancer chứa hai attention
block và một FFN bottleneck. Do FFN có cùng số tham số với một low-rank
projection, tổng tham số là:

\[
N_E
=
9(2dr+r+d)+3(2d).
\tag{39}
\]

Thành phần \(3(2d)\) là weight và bias của ba LayerNorm. Thay
\(d=256,r=16\):

\[
N_E
=
9(8\,464)+3(512)
=77\,712.
\tag{40}
\]

---

## 5. Dự đoán detection với enhanced prompt

Enhanced prompt được đưa vào frozen GroundingDINO Transformer:

\[
\left\{
\mathbf h_q
\right\}_{q=1}^{Q}
=
\mathcal D_{\bar{\theta}_d}
\left(
\left\{\mathbf F^{(\ell)}\right\},
\widetilde{\mathbf X}
\right).
\tag{41}
\]

Mỗi object query tạo bounding box và logit:

\[
\hat{\mathbf b}_q
=
\sigma
\left(
f_{\mathrm{box}}(\mathbf h_q)
+\operatorname{logit}
\left(
\mathbf r_q
\right)
\right),
\tag{42}
\]

\[
\hat{\ell}_q
=
f_{\mathrm{cls}}
\left(
\mathbf h_q,\widetilde{\mathbf X}
\right).
\tag{43}
\]

Trong implementation, detector tạo \(Q=900\) query và giữ \(K=300\) query có
logit lớn nhất:

\[
\mathcal Q_K
=
\operatorname{TopK}
\left(
\left\{\hat{\ell}_q\right\}_{q=1}^{900},
K=300
\right).
\tag{44}
\]

RarePlanes được huấn luyện như class-agnostic detection:

\[
y_{ij}=0
\qquad
\forall i,j,
\tag{45}
\]

trong khi nhãn thật vẫn được giữ riêng cho contrastive branch. Với RarePlanes,
mọi nhãn thật đều ánh xạ về lớp `plane`.

---

## 6. Detection objective

### 6.1. Hungarian matching

Ground-truth object và prediction được ghép cặp bằng Hungarian matching:

\[
\hat{\sigma}
=
\arg\min_{\sigma}
\sum_{j=1}^{n_i}
\mathcal C
\left(
y_{ij},
\mathbf b_{ij},
\hat{\ell}_{\sigma(j)},
\hat{\mathbf b}_{\sigma(j)}
\right).
\tag{46}
\]

Matching cost:

\[
\mathcal C
=
\mathcal C_{\mathrm{cls}}
+5\mathcal C_{L1}
+2\mathcal C_{\mathrm{GIoU}}.
\tag{47}
\]

Classification cost sử dụng focal formulation với:

\[
\alpha=0.25,
\qquad
\gamma=2.
\tag{48}
\]

### 6.2. Focal classification loss

Với \(p_t\) là xác suất của target:

\[
\mathcal L_{\mathrm{cls}}
=
-\alpha_t
(1-p_t)^\gamma
\log(p_t).
\tag{49}
\]

### 6.3. Bounding-box regression loss

L1 box loss:

\[
\mathcal L_{\mathrm{bbox}}
=
\frac{1}{N_{\mathrm{obj}}}
\sum_j
\left\|
\mathbf b_j
-\hat{\mathbf b}_{\hat{\sigma}(j)}
\right\|_1.
\tag{50}
\]

Với \(A\) và \(B\) là hai box, intersection over union:

\[
\operatorname{IoU}(A,B)
=
\frac{|A\cap B|}{|A\cup B|}.
\tag{51}
\]

Gọi \(C\) là box nhỏ nhất chứa cả \(A\) và \(B\):

\[
\operatorname{GIoU}(A,B)
=
\operatorname{IoU}(A,B)
-
\frac{
|C\setminus(A\cup B)|
}{
|C|
}.
\tag{52}
\]

GIoU loss:

\[
\mathcal L_{\mathrm{giou}}
=
\frac{1}{N_{\mathrm{obj}}}
\sum_j
\left[
1-
\operatorname{GIoU}
\left(
\mathbf b_j,
\hat{\mathbf b}_{\hat{\sigma}(j)}
\right)
\right].
\tag{53}
\]

### 6.4. Detection loss tổng

Theo cấu hình RarePlanes:

\[
\boxed{
\mathcal L_{\mathrm{det}}
=
2\mathcal L_{\mathrm{cls}}
+5\mathcal L_{\mathrm{bbox}}
+2\mathcal L_{\mathrm{giou}}
}.
\tag{54}
\]

Detection loss truyền gradient qua frozen detector về enhanced prompt:

\[
\frac{
\partial\mathcal L_{\mathrm{det}}
}{
\partial\theta_E
}
\neq0,
\qquad
\frac{
\partial\mathcal L_{\mathrm{det}}
}{
\partial\bar{\theta}_d
}
=0.
\tag{55}
\]

---

## 7. Region-level contrastive learning

### 7.1. Mục tiêu

Contrastive branch buộc enhanced token `plane`:

- gần feature tại ground-truth plane boxes;
- xa feature của background.

Quan hệ mong muốn:

\[
\operatorname{sim}
\left(
\texttt{plane},
\text{plane RoI}
\right)
>
\operatorname{sim}
\left(
\texttt{plane},
\text{background}
\right).
\tag{56}
\]

### 7.2. Text anchor

Với \(\mathcal P_c\) là tập token position của lớp \(c\), class-level text
prototype:

\[
\bar{\mathbf t}_c
=
\frac{1}{|\mathcal P_c|}
\sum_{j\in\mathcal P_c}
\widetilde{\mathbf X}_j
\in\mathbb R^{256}.
\tag{57}
\]

Text projection head:

\[
g_t(\mathbf u)
=
\mathbf u\mathbf W_t+\mathbf b_t,
\qquad
\mathbf W_t\in\mathbb R^{256\times128}.
\tag{58}
\]

Text embedding sau chuẩn hóa:

\[
\mathbf z_c^t
=
\frac{
g_t(\bar{\mathbf t}_c)
}{
\left\|
g_t(\bar{\mathbf t}_c)
\right\|_2
}
\in\mathbb R^{128}.
\tag{59}
\]

### 7.3. Chuyển box sang hệ tọa độ P4

Contrastive branch sử dụng spatial P4 feature:

\[
\mathbf F_{P4}
\in
\mathbb R^{1\times256\times H\times W}.
\tag{60}
\]

Feature này bị detach:

\[
\operatorname{stopgrad}
\left(
\mathbf F_{P4}
\right),
\tag{61}
\]

do đó contrastive loss không cập nhật image backbone.

Với normalized box:

\[
\mathbf b_i=(c_x,c_y,w_b,h_b),
\tag{62}
\]

tọa độ trên P4:

\[
x_1
=
\left(
c_x-\frac{w_b}{2}
\right)W,
\qquad
y_1
=
\left(
c_y-\frac{h_b}{2}
\right)H,
\tag{63}
\]

\[
x_2
=
\left(
c_x+\frac{w_b}{2}
\right)W,
\qquad
y_2
=
\left(
c_y+\frac{h_b}{2}
\right)H.
\tag{64}
\]

### 7.4. Positive region prototype

RoIAlign với output size \(1\times1\) sinh feature cho box thứ \(i\):

\[
\mathbf r_i
=
\operatorname{RoIAlign}
\left(
\mathbf F_{P4},
\mathbf b_i;
1\times1
\right)
\in\mathbb R^{256}.
\tag{65}
\]

Với \(\mathcal B_c^+\) là tập box của lớp \(c\):

\[
\bar{\mathbf r}_c^+
=
\frac{1}{|\mathcal B_c^+|}
\sum_{i\in\mathcal B_c^+}
\mathbf r_i.
\tag{66}
\]

Image projection head:

\[
g_i(\mathbf u)
=
\mathbf u\mathbf W_i+\mathbf b_i,
\qquad
\mathbf W_i\in\mathbb R^{256\times128}.
\tag{67}
\]

Positive embedding:

\[
\mathbf z_c^+
=
\frac{
g_i(\bar{\mathbf r}_c^+)
}{
\left\|
g_i(\bar{\mathbf r}_c^+)
\right\|_2
}.
\tag{68}
\]

### 7.5. Negative construction tổng quát

Trong bài toán nhiều lớp, negative của lớp \(c\) được lấy từ box thuộc lớp
khác:

\[
\mathcal B_c^-
=
\left\{
i\mid y_i\neq c
\right\}.
\tag{69}
\]

Negative prototype:

\[
\bar{\mathbf r}_c^-
=
\frac{1}{|\mathcal B_c^-|}
\sum_{i\in\mathcal B_c^-}
\mathbf r_i.
\tag{70}
\]

### 7.6. Background negative cho RarePlanes

RarePlanes là single-class detection nên:

\[
\mathcal B_{\texttt{plane}}^-=\varnothing.
\tag{71}
\]

Vì vậy, CoRA-OVD lấy negative từ background. Gọi:

\[
\Omega
=
\left\{
(u,v)
\mid
1\leq u\leq W,\,
1\leq v\leq H
\right\}
\tag{72}
\]

là tập vị trí trên P4. Với \(\mathcal R(\mathbf b_i)\) là vùng nằm trong box
thứ \(i\), background mask:

\[
\Omega_{\mathrm{bg}}
=
\Omega
\setminus
\bigcup_{i=1}^{n}
\mathcal R(\mathbf b_i).
\tag{73}
\]

Tối đa \(M=16\) vị trí background được lấy ngẫu nhiên:

\[
\mathcal S_{\mathrm{bg}}
\subseteq
\Omega_{\mathrm{bg}},
\tag{74}
\]

\[
|\mathcal S_{\mathrm{bg}}|
=
\min
\left(
16,
|\Omega_{\mathrm{bg}}|
\right).
\tag{75}
\]

Background prototype:

\[
\bar{\mathbf r}_{\mathrm{bg}}
=
\frac{1}{|\mathcal S_{\mathrm{bg}}|}
\sum_{u\in\mathcal S_{\mathrm{bg}}}
\mathbf F_{P4}(u).
\tag{76}
\]

Negative embedding:

\[
\mathbf z_c^-
=
\frac{
g_i(\bar{\mathbf r}_{\mathrm{bg}})
}{
\left\|
g_i(\bar{\mathbf r}_{\mathrm{bg}})
\right\|_2
}.
\tag{77}
\]

### 7.7. Per-class InfoNCE

Do các embedding đã được chuẩn hóa \(L_2\), dot product tương đương cosine
similarity:

\[
\operatorname{sim}(\mathbf a,\mathbf b)
=
\mathbf a^\top\mathbf b.
\tag{78}
\]

Với temperature:

\[
\tau=0.10,
\tag{79}
\]

positive và negative logit:

\[
s_c^+
=
\frac{
(\mathbf z_c^t)^\top\mathbf z_c^+
}{
\tau
},
\qquad
s_c^-
=
\frac{
(\mathbf z_c^t)^\top\mathbf z_c^-
}{
\tau
}.
\tag{80}
\]

Contrastive loss:

\[
\mathcal L_{\mathrm{con}}^{(c)}
=
-\log
\frac{
\exp(s_c^+)
}{
\exp(s_c^+)+\exp(s_c^-)
}.
\tag{81}
\]

Dạng tương đương với source:

\[
\mathcal L_{\mathrm{con}}^{(c)}
=
-s_c^+
+\log
\left[
\exp(s_c^+)+\exp(s_c^-)
\right].
\tag{82}
\]

Loss trung bình trên tập các cặp ảnh–lớp hợp lệ:

\[
\mathcal L_{\mathrm{con}}
=
\frac{1}{|\mathcal V|}
\sum_{(i,c)\in\mathcal V}
\mathcal L_{\mathrm{con},i}^{(c)}.
\tag{83}
\]

Với RarePlanes, mỗi ảnh chỉ có một lớp hợp lệ `plane`.

---

## 8. Joint detection–contrastive objective

### 8.1. Linear warm-up

Contrastive weight cực đại:

\[
\lambda_{\max}=0.05.
\tag{84}
\]

Tổng số iterations:

\[
T=6000.
\tag{85}
\]

Warm-up chiếm \(25\%\) thời gian huấn luyện:

\[
T_w
=
\frac{T}{4}
=1500.
\tag{86}
\]

Tại iteration \(t\):

\[
\lambda(t)
=
\lambda_{\max}
\min
\left(
1,
\frac{t}{T_w}
\right).
\tag{87}
\]

Cụ thể:

\[
\lambda(t)
=
0.05
\min
\left(
1,
\frac{t}{1500}
\right).
\tag{88}
\]

| Iteration \(t\) | \(\lambda(t)\) |
|---:|---:|
| 0 | 0,0000 |
| 375 | 0,0125 |
| 750 | 0,0250 |
| 1.125 | 0,0375 |
| \(\geq1.500\) | 0,0500 |

Warm-up hạn chế contrastive gradient quá mạnh khi Prompt Enhancer và projection
head còn ở trạng thái khởi tạo ngẫu nhiên.

### 8.2. Hàm mục tiêu cuối cùng

\[
\boxed{
\mathcal L_{\mathrm{total}}(t)
=
2\mathcal L_{\mathrm{cls}}
+5\mathcal L_{\mathrm{bbox}}
+2\mathcal L_{\mathrm{giou}}
+\lambda(t)\mathcal L_{\mathrm{con}}
}.
\tag{89}
\]

Gradient tới Prompt Enhancer gồm hai nguồn:

\[
\nabla_{\theta_E}
\mathcal L_{\mathrm{total}}
=
\nabla_{\theta_E}
\mathcal L_{\mathrm{det}}
+
\lambda(t)
\nabla_{\theta_E}
\mathcal L_{\mathrm{con}}.
\tag{90}
\]

Projection head chỉ nhận gradient contrastive:

\[
\nabla_{\theta_t^p,\theta_i^p}
\mathcal L_{\mathrm{total}}
=
\lambda(t)
\nabla_{\theta_t^p,\theta_i^p}
\mathcal L_{\mathrm{con}}.
\tag{91}
\]

Toàn bộ GroundingDINO bị đóng băng:

\[
\nabla_{\bar{\theta}}
\mathcal L_{\mathrm{total}}
=0.
\tag{92}
\]

---

## 9. Tối ưu hóa

Tập tham số tối ưu:

\[
\theta^\star_{\mathrm{CoRA-OVD}}
=
\arg\min_{\theta_E,\theta_t^p,\theta_i^p}
\frac{1}{N}
\sum_{i=1}^{N}
\mathcal L_{\mathrm{total}}^{(i)}.
\tag{93}
\]

Optimizer:

\[
\operatorname{Adam}
\left(
\eta=10^{-4}
\right).
\tag{94}
\]

Weight decay:

\[
\omega_E=0,
\qquad
\omega_{\mathrm{proj}}=10^{-3}.
\tag{95}
\]

Hai parameter group trong optimizer:

\[
\Theta_1=\theta_E,
\qquad
\Theta_2=\left\{\theta_t^p,\theta_i^p\right\}.
\tag{96}
\]

Việc regularize projection head giúp hạn chế nghiệm suy biến trong không gian
contrastive, trong khi Enhancer được tối ưu trực tiếp không dùng weight decay.

---

## 10. Thuật toán huấn luyện

### Algorithm 1: CoRA-OVD Training

**Đầu vào:** frozen GroundingDINO \(\mathcal G_{\bar{\theta}}\), prompt \(p\),
tập few-shot \(\mathcal D\), số iteration \(T\), temperature \(\tau\),
contrastive weight \(\lambda_{\max}\).

1. Mã hóa prompt và cache:

   \[
   \mathbf X\leftarrow
   \mathcal T_{\bar{\theta}_t}(p).
   \tag{97}
   \]

2. Khởi tạo \(\mathcal E_{\theta_E}\), \(g_t\) và \(g_i\).
3. Với mỗi iteration \(t=0,\ldots,T-1\):
   1. Lấy mini-batch \(\{(x_i,\mathcal Y_i)\}_{i=1}^{B}\).
   2. Trích xuất frozen multi-scale image features.
   3. Tạo image-conditioned prompt:

      \[
      \widetilde{\mathbf X}_i
      =
      \mathcal E_{\theta_E}
      (\mathbf X,\mathbf M_i).
      \tag{98}
      \]

   4. Dự đoán box và confidence bằng frozen detector.
   5. Hungarian matching prediction với ground truth.
   6. Tính \(\mathcal L_{\mathrm{det}}\).
   7. RoIAlign P4 tại ground-truth plane boxes.
   8. Tính positive plane prototype.
   9. Lấy tối đa 16 background positions ngoài toàn bộ ground-truth box.
   10. Tính negative background prototype.
   11. Chiếu text, positive và negative sang không gian 128 chiều.
   12. Tính \(\mathcal L_{\mathrm{con}}\).
   13. Cập nhật contrastive weight \(\lambda(t)\).
   14. Tính \(\mathcal L_{\mathrm{total}}\).
   15. Backpropagation chỉ qua Enhancer và projection heads.
   16. Adam update.
4. Đánh giá định kỳ và lưu checkpoint có AP cao nhất.

---

## 11. Suy luận

Tại inference, projection heads và contrastive branch không được sử dụng:

\[
g_t,\ g_i
\quad
\text{được loại bỏ}.
\tag{99}
\]

Enhanced prompt:

\[
\widetilde{\mathbf X}
=
\mathcal E_{\theta_E^\star}
\left(
\mathcal T_{\bar{\theta}_t}(p),
\mathbf M
\right).
\tag{100}
\]

Dự đoán:

\[
\left\{
\left(
\hat{\mathbf b}_q,
\hat{s}_q
\right)
\right\}_{q=1}^{K}
=
\mathcal G_{\bar{\theta}}
\left(
x,\widetilde{\mathbf X}
\right).
\tag{101}
\]

Giữ box có confidence:

\[
\hat{s}_q>0.05.
\tag{102}
\]

Inference overhead chỉ đến từ Prompt Enhancer:

\[
N_{\mathrm{inference-extra}}
=77\,712.
\tag{103}
\]

---

## 12. Thiết lập thực nghiệm RarePlanes

### 12.1. Dữ liệu

| Thuộc tính | Giá trị |
|---|---:|
| Số ảnh train đầy đủ | 5.815 |
| Số annotation train | 18.393 |
| Số ảnh được chọn để thích nghi | 50 |
| Seed chọn ảnh | 42 |
| Số ảnh test | 2.710 |
| Số annotation test | 6.812 |
| Lớp đánh giá | `plane` |

Tên checkpoint có trường `1shot`, nhưng data loader thực tế chọn cố định 50 ảnh
train. Vì vậy, paper nên mô tả giao thức là **50-image few-shot adaptation**,
không nên diễn giải theo nghĩa một ảnh cho mỗi lớp.

### 12.2. Data augmentation

Ảnh huấn luyện được biến đổi bởi:

1. random resize với cạnh mục tiêu 800 và `max_size=1333`;
2. tensor conversion;
3. random sharpness với factor 0,8 và xác suất 0,25;
4. color jitter với brightness 0,1 và hue 0,1;
5. ImageNet normalization:

\[
\boldsymbol\mu
=
(0.485,0.456,0.406),
\tag{104}
\]

\[
\boldsymbol\sigma
=
(0.229,0.224,0.225).
\tag{105}
\]

### 12.3. Hyperparameter

| Hyperparameter | Giá trị |
|---|---:|
| GroundingDINO backbone | Swin-T |
| Prompt | `plane .` |
| Setting | unseen |
| Batch size | 2 |
| Iterations | 6.000 |
| Evaluation interval | 1.000 |
| Learning rate | \(10^{-4}\) |
| Attention rank \(r\) | 16 |
| FFN bottleneck \(r_f\) | 16 |
| Attention heads \(h\) | 8 |
| Embedding dimension \(d\) | 256 |
| Projection dimension \(d_p\) | 128 |
| Contrastive weight \(\lambda_{\max}\) | 0,05 |
| Temperature \(\tau\) | 0,10 |
| Contrastive warm-up | 1.500 iterations |
| Maximum background samples | 16 |
| Box threshold | 0,05 |
| Trainable parameters | 143.504 |
| Inference extra parameters | 77.712 |
| Thời gian huấn luyện ghi nhận | 45,82 phút |


## 13. Kết quả thực nghiệm

### 13.1. Loss tại mini-batch cuối

| Loss | Giá trị |
|---|---:|
| \(\mathcal L_{\mathrm{cls}}\) | 0,032610 |
| \(\mathcal L_{\mathrm{bbox}}\) | 0,022713 |
| \(\mathcal L_{\mathrm{giou}}\) | 0,219529 |
| \(\mathcal L_{\mathrm{con}}\) | 0,000039 |
| \(\mathcal L_{\mathrm{total}}\) | 0,617845 |

Giá trị contrastive loss rất nhỏ ở cuối training cho thấy positive similarity
đã lớn hơn negative similarity trên các mini-batch cuối. Tuy nhiên, không nên
dùng riêng giá trị loss cuối để kết luận khả năng tổng quát hóa; AP trên tập
đánh giá vẫn là tiêu chí chính.

---

## 14. Phân tích cơ chế cải thiện

### 14.1. Giảm domain gap của prompt

Prompt `plane` từ BERT là một biểu diễn ngữ nghĩa tổng quát. Ảnh RarePlanes là
ảnh hàng không với:

- góc nhìn từ trên cao;
- kích thước đối tượng thay đổi mạnh;
- máy bay có thể rất nhỏ;
- background sân bay có nhiều cấu trúc gây nhiễu.

Cross-attention:

\[
\widetilde{\mathbf X}
=
\mathcal E(\mathbf X,\mathbf M)
\tag{107}
\]

cho phép cùng một prompt được điều chỉnh theo nội dung của từng ảnh, thay vì
dùng một embedding cố định cho mọi trường hợp.

### 14.2. Tăng phân tách plane–background

Detection loss học khả năng sinh box, nhưng không áp đặt trực tiếp rằng token
`plane` phải gần plane RoI và xa background. Contrastive loss bổ sung ràng
buộc:

\[
(\mathbf z^t)^\top\mathbf z^+
>
(\mathbf z^t)^\top\mathbf z^-.
\tag{108}
\]

Điều này đặc biệt phù hợp với RarePlanes vì bài toán chính là phân biệt máy bay
với nền sân bay.

### 14.3. Bảo toàn tri thức open-vocabulary

Do GroundingDINO bị đóng băng:

\[
\bar{\theta}^{\,\star}
=
\bar{\theta}^{\,0},
\tag{109}
\]

tri thức tiền huấn luyện được giữ nguyên. Adaptation chỉ diễn ra qua một module
nhỏ, giảm nguy cơ catastrophic forgetting.

### 14.4. Hiệu quả tham số

Tổng tham số huấn luyện chỉ 143.504, nhỏ hơn \(0,1\%\) mô hình nền. CoRA-OVD vì
thế phù hợp với few-shot adaptation và hạn chế overfitting hơn so với
fine-tune toàn bộ detector.

---

## 15. Hạn chế

### 15.1. Negative chỉ là background

RarePlanes là single-class. Contrastive branch không học quan hệ phân biệt giữa
các loại máy bay:

\[
\text{small aircraft}
\quad\text{vs.}\quad
\text{large aircraft}.
\tag{110}
\]

Nó chỉ học:

\[
\text{plane}
\quad\text{vs.}\quad
\text{background}.
\tag{111}
\]

### 15.2. Background sampling ngẫu nhiên

Chỉ tối đa 16 background locations được lấy ngẫu nhiên. Các negative này có
thể quá dễ và không đại diện cho hard negative như mái nhà, xe hoặc cấu trúc
sân bay giống máy bay.

### 15.3. Lựa chọn best checkpoint

Source đánh giá định kỳ trên evaluation split và chọn checkpoint có AP cao
nhất. Nếu evaluation split chính là test split, kết quả có thể bị thiên lệch.
Paper nên dùng validation set độc lập để chọn checkpoint.

### 15.4. Một seed

Kết quả hiện tại chủ yếu đến từ một lần chạy. Cần báo cáo:

\[
\mu_{\mathrm{AP}}
\pm
\sigma_{\mathrm{AP}}
\tag{113}
\]

trên ít nhất ba random seed.

### 15.5. Numerical stability

Implementation tính trực tiếp:

\[
\log
\left[
\exp(s^+)+\exp(s^-)
\right].
\tag{114}
\]

Về mặt số học, dạng ổn định hơn là:

\[
\operatorname{logsumexp}
\left(
s^+,s^-
\right).
\tag{115}
\]

Đây là cải tiến nên áp dụng khi mở rộng temperature hoặc similarity range.

---

## 16. Đoạn mô tả phương pháp có thể dùng trong paper

### 16.1. Bản tiếng Việt

> Chúng tôi đề xuất CoRA-OVD: Context-Adaptive Prompt Modulation with Auxiliary Region Alignment for Few-Shot Open-Vocabulary Object Detection, một
> phương pháp thích nghi tham số thấp cho open-vocabulary object detection.
> CoRA-OVD giữ cố định toàn bộ GroundingDINO và sử dụng một Transformer decoder
> hạng thấp để điều chỉnh embedding của prompt theo đặc trưng ảnh đa mức.
> Enhanced prompt được tối ưu đồng thời bởi detection loss và region-level
> contrastive loss. Cụ thể, đặc trưng của token lớp được kéo gần prototype thu
> được bằng RoIAlign tại các ground-truth box và được đẩy xa prototype của
> background. Hai projection head chỉ được sử dụng trong huấn luyện và bị loại
> bỏ khi suy luận. Thiết kế này chỉ tối ưu 143.504 tham số, đồng thời bảo toàn
> tri thức open-vocabulary của detector tiền huấn luyện.

### 16.2. English version

> We propose CoRA-OVD: Context-Adaptive Prompt Modulation with Auxiliary Region Alignment for Few-Shot Open-Vocabulary Object Detection, a
> parameter-efficient adaptation approach for open-vocabulary object
> detection. CoRA-OVD freezes the entire GroundingDINO detector and introduces a
> low-rank Transformer decoder that conditions textual prompt embeddings on
> multi-scale image features. The enhanced prompts are jointly optimized using
> the standard detection objective and a region-level contrastive objective.
> Specifically, each class-token representation is pulled toward a positive
> prototype obtained by RoIAlign over ground-truth regions and pushed away
> from a background prototype. The two projection heads are used only during
> training and are discarded at inference. Overall, CoRA-OVD optimizes only
> 143,504 parameters while preserving the open-vocabulary knowledge of the
> pretrained detector.

---

## 17. Bảng ký hiệu

| Ký hiệu | Ý nghĩa |
|---|---|
| \(x\) | Ảnh đầu vào |
| \(p\) | Prompt văn bản |
| \(\mathbf X\) | Frozen text embedding |
| \(\widetilde{\mathbf X}\) | Enhanced text embedding |
| \(\mathbf F^{(\ell)}\) | Image feature mức \(\ell\) |
| \(\mathbf M\) | Visual-token memory P4 và P5 |
| \(\mathbf F_{P4}\) | Spatial P4 feature cho RoIAlign |
| \(d\) | Embedding dimension, \(d=256\) |
| \(r\) | Attention rank, \(r=16\) |
| \(r_f\) | FFN bottleneck, \(r_f=16\) |
| \(d_p\) | Contrastive projection dimension, \(d_p=128\) |
| \(\mathbf z_c^t\) | Normalized class text embedding |
| \(\mathbf z_c^+\) | Positive region embedding |
| \(\mathbf z_c^-\) | Negative/background embedding |
| \(\tau\) | Contrastive temperature |
| \(\lambda(t)\) | Warmed-up contrastive weight |
| \(\mathcal L_{\mathrm{det}}\) | Detection loss |
| \(\mathcal L_{\mathrm{con}}\) | Contrastive loss |
| \(\theta_E\) | Prompt Enhancer parameters |
| \(\theta_t^p,\theta_i^p\) | Projection-head parameters |

---

## 18. Kết luận

CoRA-OVD kết hợp image-conditioned low-rank prompt enhancement với region-level
contrastive learning. Low-rank self-attention và cross-attention cho phép
prompt thích nghi theo từng ảnh; detection objective duy trì khả năng dự đoán
box; contrastive objective tăng liên kết giữa token `plane`, plane RoI và
background. Trên RarePlanes, phương pháp đạt:

\[
\boxed{
\operatorname{AP}=57.20,
\qquad
\operatorname{AP50}=90.55
}.
\tag{116}
\]

Thiết kế chỉ tối ưu 143.504 tham số khi train và giữ lại 77.712 tham số phụ khi
inference. Kết quả cho thấy CoRA-OVD là một hướng thích nghi hiệu quả cho
open-vocabulary detection trong điều kiện dữ liệu hạn chế, đồng thời vẫn còn
dư địa cải thiện ở hard-negative mining, protocol cùng ngân sách, validation
độc lập và đánh giá nhiều seed.
