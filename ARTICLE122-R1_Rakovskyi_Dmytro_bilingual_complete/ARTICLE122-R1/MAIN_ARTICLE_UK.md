---
title: "Йорданово-алгебричні основи та дев’ять структурних шляхів до Стандартної моделі"
subtitle: "Математична реконструкція CCDR з перевіркою за вихідним кодом — ARTICLE122-R1"
author: "Rakovskyi Dmytro"
lang: uk-UA
---

# Анотація

Реконструйовано реалізований алгебричний зміст програми CCDR у стані репозиторію `b5a6450dc4cd123c876fe92e3cc0b2163e0c4711`. Дев’ять шляхів утворюють добуток трьох геометрій джерела — CDT, CST, CFS — і трьох алгебричних основ — DA/O, Two-Tier та Exceptional Jordan Pair (EJP, виняткова йорданова пара). Їхня математична наповненість нерівномірна. Винятковий напрям містить явні раціональні конструкції алгебри Альберта та пари бі-Келі, розклади Пірса, ланцюги стабілізаторів, кліффордові переплітачі й умовні градуйовані розширення. Нові модулі, породжені джерелом, і повні скінченні ферміонні дії дають точні конструкції симетрій, локальних аномальних слідів, графового оператора Вільсона та оператора перекриття. Для вибраних загальних наслідків наведено доведення окремо від скінченних експортованих контролів. Порівняння власної ізотропії показує, що кандидати однакової розмірності можуть мати нееквівалентні представлення: у контрольному прикладі центральні моменти дорівнюють $7/48$ і $19/120$. Старі методи-заглушки не вважаються доказами. Повна фізична Стандартна модель, її зв’язність, три фізичні покоління та неперервна квантова теорія поля не виведені. Це видання містить змістовну реконструкцію та машинозчитуваний індекс, але не засвідчує вичерпної семантичної перевірки кожної операції. Java/Maven і компіляція TeX у поточному середовищі недоступні; історичні Java-протоколи відокремлено від нового незалежного відтворення Python.

# 1. Вступ і межі дослідження

Математичне питання вужче, ніж можливість розмістити представлення Стандартної моделі у винятковій алгебрі. Потрібно встановити, чи випливають ці структури зі справжніх об’єктів джерела CCDR, допустимих стрілок і заявленого механізму редукції. Вкладення доводить можливість розміщення. Теорема вибору повинна додатково виділити його з даних джерела. Фізичне виведення також потребує полів, області визначення, дійсної структури та сумісної динаміки.

Публічна дослідницька гілка — `ccdr-derivation-audit`. Її віддалена вершина збігається з указаним початковим SHA; батьківський коміт — `d1dd91b36927ae159f0ba1cca4fdd12b22aef04c`. Просування гілки не виявлено. Статейна гілка — `article/ccdr-nine-path-jordan-derivation`. Використано зафіксоване публічне дерево, а не стару робочу копію session101. Виробничий код виведень не змінювався.

Стаття відокремлює реконструйовані твердження від проіндексованих джерел. Додаток містить доведення, досьє шляхів і контракти нових класів. Каталог надає хеші, сигнатури методів, посилання на реєстрацію й тести. Наявність посилання не засвідчує істинності кожного коментаря у файлі.

# 2. Дослідницьке питання й епістемічні позначення

`GENERAL_PROVED` означає явне доведення в зазначеній алгебричній категорії. `CONDITIONAL_PROVED` зберігає додаткові гіпотези або оснащення. `FINITE_EXACT` стосується конкретного точного носія чи вичерпного скінченного обчислення коефіцієнтів; `FINITE_CONTROL` — окремого прикладу або регресії. `PHENOMENOLOGICAL_INPUT`, `ANALYTIC_ONLY`, `HISTORICAL`, `UNREGISTERED`, `QUARANTINED`, `UNDERDETERMINED`, `OBSTRUCTED` мають буквальний зміст. Точний алгоритм із заданими входами може реалізувати умовну теорему, перевірену лише скінченними контролями.

Конструктор, що приймає потрібний ранг сімей, не виводить цей ранг. Метод `deriveConnection`, який повертає порожній список, не доводить існування зв’язності. Повна класифікація для фіксованого зовнішнього підняття не виводить саме підняття. Ідентифікатори J01–J08 та T01 і далі відсилають до машинозчитуваних реєстрів. Їхні статуси належать конкретному твердженню, а не всьому шляху.

# 3. Основний інваріант і розмірнісна редукція

Керівний механізм CCDR — **локальна асинхронна редукція по одній розмірності за раз із локальним насиченням $\chi_D^{\mathrm{sat}}\to1$**. У CCDR v7.10, §§1.1–1.2 і 3, введено відношення ентропії до розмірнісно залежної межі. Synthesis v3.9 зберігає локальне асинхронне ядро. Це фізичні передумови автора, а не наслідки скінченних йорданових обчислень.

Локальне насичення не тотожне рангу один матриці густини. Зниження йорданового рангу не означає автоматично зниження просторової розмірності. Завершене згортання не визначає фізичне поле. Операційне припущення однієї події за раз не виводить її швидкості, тригера чи орієнтації. Механізм не замінюється одночасним глобальним колапсом або коливальною кристалізацією.

Скінченний кривинний функціонал згортання CDT дає вужчий результат. Стаціонарні напрями є власними векторами заданої додатної квадратичної форми; просте найменше власне значення вибирає пряму, але не орієнтований вектор. За відсутності замкнених петель функціонал нульовий і нічого не вибирає. [CDTRefinementDynamics:11–22](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/topology/CDTRefinementDynamics.java#L11-L22)

# 4. Коефіцієнти, добутки та позначення

Основні точні поля — $\mathbb Q$ та $K=\mathbb Q(i)$; задані мультиквадратичні розширення обслуговує `Session94Field` і його адаптери. Перенесення раціональної тотожності на $K$ або $\mathbb C$ обґрунтовується мультилінійністю чи рівністю поліноміальних коефіцієнтів. Додатність потребує вибраного дійсного вкладення й не випливає з комплексифікації.

$A^T$ — транспонування, $A^\dagger=\overline A^T$ — ермітове спряження; $A^\sharp=G^{-1}A^\dagger G$ визначено лише для невиродженого $G$. Форма S120 може бути виродженою або невизначеною, тоді як спектральний знак S122 окремо вимагає $G>0$. Змішування цих областей руйнує спектральний аргумент.

$S^+=\Lambda^{\mathrm{even}}K^5$ має розмірність 16, повний зовнішній модуль — 32. У розділах про джерело $W$ є лінійною оболонкою міток; у старому позначенні бі-Келі це також назва 16-вимірного потрійного носія. Словник фіксує перевантаження. Стрілка джерела й заміна координатного репера є різними відображеннями.

# 5. Виконувана архітектура та докази

Збережено архітектуру $\mathrm{Algebra}\to$ конкретна зареєстрована операція $\to\mathrm{MathTool}\to$ типізований потік $\to$ перевірка. Паралельний механізм виведення не створювався. `Session105TypedGraph` організовує виклики, а не містить нову математику. [Session105TypedGraph:1–44](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session105TypedGraph.java#L1-L44) [MathTool:1–58](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/algebra/imp/MathTool.java#L1-L58)

S121 та S122 не мають окремих власників реєстрації: операції розміщено на ініціалізованому власнику S120. Справжні назви включають `certified-source-overlap-s122`, `source-edge-wilson-s122-c1`, `native-source-isotropy-s122-c2`. Перевірки тотожності батьківських об’єктів забороняють підставляти іншу дію тієї самої розмірності. [CCDRSession120Operations:44–84](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java#L44-L84)

Виконуване означення, математичний наслідок, результат перевірки й фізичне тлумачення — чотири різні категорії. Успішний тест належить третій. Коментар у коді не стає автоматично доведенням. Особливо це важливо для старих класів Гіґґса й документів, де «повним» названо запропонований ланцюг.

# 6. Основи йорданових алгебр

Йорданова алгебра над полем характеристики нуль — комутативна алгебра $(J,\circ)$ з тотожністю

$$x^2\circ(x\circ y)=x\circ(x^2\circ y),\qquad x^2=x\circ x.$$

Раціональний носій Альберта в репозиторії справді зберігає 27 координат $(a,b,c,x[8],y[8],z[8])$ матриці

$$A=\begin{pmatrix}a&x&y\\\bar x&b&z\\\bar y&\bar z&c\end{pmatrix},\qquad A\circ B=\tfrac12(AB+BA).$$

Матричне множення використовує лише попарні добутки власної алгебри октоніонів. Асоціативність октоніонних матриць не припускається. Після добутку явно перевіряється ермітовість. [AlbertJordanElement:8–28](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/linear/AlbertJordanElement.java#L8-L28)

Йорданова тотожність є поліноміальною; кілька випадкових прикладів її не доводять. Перевірник тотожності пари перебирає всі базисні п’ятірки для фіксованих структурних тензорів. Успішний вичерпний сертифікат через мультилінійність поширюється на всі вектори поля. Сам конструктор цього перебору не виконує. [JordanPairStructure:128–172](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/JordanPairStructure.java#L128-L172)

Степенева асоціативність належить абстрактній теорії йорданових алгебр, а не назві Java-класу. Тут застосовуються явні поліноміальні операції або сформульовані йорданові гіпотези. Фонові конвенції наведено у працях Джекобсона й Лооса [B2–B3].

# 7. Слід, кубічна норма, приєднаний елемент і простори Пірса

Для наведених координат реалізовано

$$t(A)=a+b+c,$$
$$N(A)=abc-a\lVert z\rVert^2-b\lVert y\rVert^2-c\lVert x\rVert^2+2\operatorname{Re}((xz)\bar y).$$

Дужки в останньому доданку є частиною конвенції. Нехай $s(A)=\tfrac12(t(A)^2-t(A\circ A))$, $A^\#=A\circ A-t(A)A+s(A)1$. Код повертає $A^{-1}=A^\#/N(A)$ лише за $N(A)\ne0$ та обчислює нев’язку $A^3-t(A)A^2+s(A)A-N(A)1$. Наявність операції нев’язки ще не доводить її тотожного занулення. [AlbertJordanElement:26–34](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/linear/AlbertJordanElement.java#L26-L34)

Діагональні ідемпотенти дають конкретний йорданів репер. Для примітивного діагонального ідемпотента Альберта розмірності Пірса при власних значеннях $1,1/2,0$ становлять $1,16,10$. Для мінімального трипотента бі-Келі це $1,10,5$. Йдеться про різні носії. Проєктори та спільні сектори обчислює `JordanTripleAnalysis`; вони використовуються у представленому ланцюгу Стандартної моделі. [JordanTripleAnalysis:1–178](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/JordanTripleAnalysis.java#L1-L178) [BiCayleyStandardModelChain:64–90](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/BiCayleyStandardModelChain.java#L64-L90)

# 8. Виняткові йорданові пари: точний зміст EJP

EJP означає **Exceptional Jordan Pair — виняткова йорданова пара**, що явно зафіксовано в записах P7–P9 та фабриках. Пара має різні носії $V^+,V^-$ і добутки $\{x,y,z\}_\sigma$, де $x,z\in V^\sigma$, $y\in V^{-\sigma}$. Необов’язкова інволюція $\kappa$ обмінює носії антилінійно; вона не є білінійним ототожненням протилежних градацій. [JordanPairStructure:11–26](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/JordanPairStructure.java#L11-L26)

Обидва носії пари Альберта отримуються розширенням скалярів власної алгебри, а

$$\{x,y,z\}=(x\circ y)\circ z+(z\circ y)\circ x-(x\circ z)\circ y.$$

Пара бі-Келі використовує октоніонні рядки й стовпці довжини два. У рядковій формулі добуток асоційовано праворуч, у стовпчиковій — ліворуч. Буквальне альтернативне прочитання стовпчикової формули збережено як відтворюваний невдалий контроль. Асоціативне перетворення змінило б структуру. [ExceptionalJordanPairs:13–24](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/ExceptionalJordanPairs.java#L13-L24) [ExceptionalJordanPairs:137–188](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/ExceptionalJordanPairs.java#L137-L188)

Отже, ланцюг починається з даних композиційної алгебри, переходить до йорданового добутку, окремо збережених тензорів пари, внутрішніх операторів і модулів Пірса. Перші стрілки — реалізовані конструкції; тотожності потребують коефіцієнтного доведення чи вичерпного сертифіката. Назви частинок не є аксіомами пари.

# 9. TKK, виняткові алгебри Лі та шари Фрейденталя

Для пари $D(x,y)z=\{x,y,z\}$, $\delta(x,y)=(D(x,y),-D(y,x))$. Тотожність пари рівносильна

$$[D(a,b),D(c,d)]=D(D(a,b)c,d)-D(c,D(b,a)d).$$

Звідси випливає замкненість лінійної оболонки внутрішніх операторів відносно комутатора й триградуйована конструкція TKK. Код обчислює блоки, а не визначає тип Лі лише за розмірністю. [JordanPairStructure:91–103](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/JordanPairStructure.java#L91-L103) [JordanPairStructure:175–210](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/JordanPairStructure.java#L175-L210) [ExceptionalLieCertificates:1–238](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/ExceptionalLieCertificates.java#L1-L238)

Градуйоване джерело бі-Келі має розмірності $16+46+16=78$. Подальші відображення в зовнішньо допущену виняткову ціль є умовними вкладеннями, а не власною індукцією E8. Критерій S110 за фіксованого D5 — $\phi(u)=1$, де вектор і дуальний ковектор незалежні; підстановка $\phi=u^\dagger$ не дозволяється мовчки. [Session110Graded:69–90](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session110Graded.java#L69-L90)

FTS/E7 — додаткова справжня реалізація. S116 споживає батьківську конструкцію Фрейденталя S71 і задає явні порівняння A5/A2 з вибраними підполем октоніонів, підалгеброю Картана й детермінантними даними. Вибір фізичних поколінь із джерела не доведено. Порівняння D7 не є вкладенням D7 в E7. [Session116Adjoint:1–115](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session116Adjoint.java#L1-L115) [Session116D7:6–25](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session116D7.java#L6-L25)

![Йорданів ланцюг залежностей: пунктир не позначає доведеної фізичної стрілки.](figures/jordan_chain.png)

# 10. Основа алгебр із діленням / Діксона

Реалізована схрещена алгебра

$$A=(K\otimes_{\mathbb Q}\mathbb H_{\mathbb Q}\otimes_{\mathbb Q}\mathbb O_{\mathbb Q})\rtimes C_2$$

має два блоки по 32 координати над $K$, тобто 64 комплексні або 128 раціональних координат. Автоморфізм октоніонного градуювання $\alpha$ фіксує кватерніонний зріз і змінює знак решти чотирьох координат. Для $u^2=1$, $ua=\alpha(a)u$ маємо

$$(a+bu)(c+du)=(ac+b\alpha(d))+(ad+b\alpha(c))u.$$

Добуток неасоціативний. Спряження, парнісні проєкції й матриці регулярного множення явні. Регулярна матриця задає лінійний оператор множення, але не асоціативне точне вкладення всього неасоціативного добутку. [RationalDixonZ2:9–14](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/numbers/RationalDixonZ2.java#L9-L14) [RationalDixonZ2:130–177](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/numbers/RationalDixonZ2.java#L130-L177)

DA/O містить справжні задачі комутантів, компактних підалгебр і модулів. Геометричний зв’язок залежить від шляху. Тотожне перенесення внутрішньої алгебри на інший регулятор не переносить теореми про кіральний оператор Дірака, вибраний гіперзаряд або фізичну зв’язність. [DAOCommutantDerivation:1–1001](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/numbers/DAOCommutantDerivation.java#L1-L1001) [DAOHyperchargeAnomalyAnalysis:1–56](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/numbers/DAOHyperchargeAnomalyAnalysis.java#L1-L56)

# 11. Основа Two-Tier

Two-Tier відокремлює неасоціативну коефіцієнтну/граничну конструкцію від асоціативної скрученої ґраткової або операторної цілі. Граничне згортання може бути адитивним і сюр’єктивним, не зберігаючи множення. Комплексні чи кватерніонні обмеження можуть існувати, хоча повне вкладення неможливе. [TwoTierAlgebra:1–699](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/numbers/TwoTierAlgebra.java#L1-L699) [RationalTwistedLatticeAlgebra:1–173](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/numbers/RationalTwistedLatticeAlgebra.java#L1-L173) [TwoTierBoundaryFoldAnalysis:1–77](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/numbers/TwoTierBoundaryFoldAnalysis.java#L1-L77)

Загальна перешкода проста: якщо $f:A\hookrightarrow B$ ін’єктивне й мультиплікативне, а $B$ асоціативна, то $f((ab)c-a(bc))=0$ зануляє кожен асоціатор у $A$. У коді збережено ненульові асоціатори; отже, повне вкладення неможливе. Це не забороняє лінійні представлення, менші асоціативні зрізи або інші потрійні структури. Стару перешкоду для звичайних диференціювань не можна поширювати на ширшу потрійну оболонку без нового доведення. [TwoTierAssociatorOperatorAlgebra:1–1104](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/numbers/TwoTierAssociatorOperatorAlgebra.java#L1-L1104) [FullTwoTierDerivationAlgebra:1–1044](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/numbers/FullTwoTierDerivationAlgebra.java#L1-L1044)

Записи шляхів відрізняють нові скінченні тензорні дії від ранніх чотиризначних мостів. Твердження, що таких дій немає, застаріло, але повна мультиплікативна перешкода чинна. Збереження негативної теореми не означає зупинки всієї подальшої математики.

# 12. Геометрії джерела й архітектура дев’яти шляхів

CDT — причинні динамічні тріангуляції; скінченні дані включають симплекси, фоліацію/часові мітки, інцидентність, перенесення граней і задані метрики. CST — напрям теорії причинних множин із частковими порядками, ребрами, інтервалами та інцидентними операторами. CFS — напрям причинних ферміонних систем, у скінченних моделях заданий самоспряженими операторами, спектральними вагами, мірами й обмеженнями. Такі значення підтримані авторськими документами й виконуваними носіями. Жоден скінченний носій не є повною неперервною теорією. [FiniteCausalTriangulation:1–373](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/topology/FiniteCausalTriangulation.java#L1-L373) [FiniteCausalSet:1–850](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/topology/FiniteCausalSet.java#L1-L850) [FiniteCausalFermionSystem:1–964](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/numbers/FiniteCausalFermionSystem.java#L1-L964)

| Джерело | DA/O | Two-Tier | EJP |
|---|---|---|---|
| CDT | P1 | P4 | P7 |
| CST | P2 | P5 | P8 |
| CFS | P3 | P6 | P9 |

Далі кожне досьє зберігає власне джерело й кінцеві обмеження. «Скінченне точне» означає наявність конструкції на заданому носії, а не виведення всіх фізичних залежностей. Історичні реєстри датовані; поточний SHA не робить старий статус новою теоремою.

![Матриця архітектури, а не теорема еквівалентності.](figures/nine_path_matrix.png)

# 13. Шлях P1 — CDT / DA/O

**Математичний статус: `FINITE_EXACT + CONDITIONAL_PROVED; PHYSICAL_UNRESOLVED`.**

Початкова геометрія — справжня грань між склеєними чотиривимірними симплексами CDT, а не довільна матриця з назвою «геометрія». Грань і вільний параметр $\alpha$ визначають форми Грама, нормалі зрізів, $\gamma=g(n,n)$ та алгебру Келі–Діксона $\mathbb O_\gamma$. Для одиниці подвоєння $e_4^2=\gamma$; далі обчислюються $J=L_{e_4}$ і колірний стабілізатор. Поле $L=\mathbb Q(\sqrt{-\gamma})$ та колірне/модульне відображення побудовано явно. Метод `fromSlabFace` повертає раціональне відображення $32\times32$ зі звуженням скалярів за наявності свідка; старий конструктор довільних матриць цього не робить. [CDTToDAO_Coupling:10–46](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/topology/CDTToDAO_Coupling.java#L10-L46)

Це залежний від геометрії алгебричний міст із заданими параметром CDT і цільовою моделлю DA/O. Ранні обчислення коланцюгів, оператора Келера–Дірака, кратностей і подрібнення належать саме цьому шляху. Реєстр містить обмеження додатності, подрібнення та кількох скалярних копій. Йорданова структура не стає власною структурою шляху лише через наявність октоніонів. Результат P7 щодо алгебри Альберта сюди не переноситься.

Фізична неперервна динаміка, вибраний кіральний модуль, глобальні поля та реалістичні сектори Гіґґса й ароматів залишаються окремими зобов'язаннями. Локальне відображення зберігає лише доведені структури. Java-тести наведено в каталозі, але в цьому виданні їх не запускали.

Точні історичні рядки критеріїв (Session70; не нове рішення S122; дослівні первинні назви):

| Gate | Scope | Author | All extensions |
|---|---|---|---|
| P1.N1 | chiral fermion carrier | BLOCKED | CONDITIONAL |
| P1.N2 | gauge group, global form, hypercharge | BLOCKED | CONDITIONAL |
| P1.N3 | index / three families | BLOCKED | CONDITIONAL |
| P1.N4 | one Higgs doublet / EWSB | BLOCKED | BLOCKED |
| P1.N5 | Yukawa / masses | BLOCKED | CONDITIONAL |
| P1.N6 | gauge kinetic action / couplings | BLOCKED | BLOCKED |


Зафіксований історичний реєстр: https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/docs/derivations/CDT_DAO/PATH_STATUS.md

# 14. Шлях P2 — CST / DA/O

**Математичний статус: `FINITE_EXACT; OBSTRUCTED[faithful incidence map]; PHYSICAL_UNRESOLVED`.**

Скінченний причинний порядок $C$ задає інцидентну алгебру $I(C)$ та радикал $N=\operatorname{span}\{e_{xy}:x<y\}$. Реалізація обчислює розмірності $N,N^2$ та індекс нільпотентності. У заданому колірному/$J$-комутанті DA/O кожен допустимий гомоморфізм зануляє $N^2$. Тому ланцюг із трьох елементів виключає точність такого представлення. Порожній результат `constructMap` фіксує перешкоду, а не успішно виведене відображення. [CSTToDAO_Coupling:9–16](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/topology/CSTToDAO_Coupling.java#L9-L16) [CSTToDAO_Coupling:34–54](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/topology/CSTToDAO_Coupling.java#L34-L54)

Скінченні частково впорядковані множини, ребра, інтервали та оцінювачі розмірності мають точні або явно чисельні реалізації. Група автоморфізмів порядку не визначає автоматично внутрішню калібрувальну алгебру. Тотожне відображення спільного внутрішнього множника стосується лише цього множника. Історичні перешкоди для запізнювальних операторів і симетричних спектрів обмежені відповідними кандидатами.

Власний йорданів об'єкт і вибраний джерелом фізичний 16-становий модуль тут не доведені. Перенесення калібрувального вмісту й гіперзаряду умовне. Неперервна динаміка CST, фізична кіральність, три покоління, скалярний потенціал і кінетичний граничний перехід відкриті. Спільна ціль DA/O не доводить еквівалентності з P1.

Точні історичні рядки критеріїв (Session70; не нове рішення S122; дослівні первинні назви):

| Gate | Scope | Author | All extensions |
|---|---|---|---|
| P2.N1 | chiral fermion carrier | BLOCKED | BLOCKED |
| P2.N2 | gauge group, global form, hypercharge | BLOCKED | CONDITIONAL |
| P2.N3 | three families | BLOCKED | BLOCKED |
| P2.N4 | one Higgs doublet | BLOCKED | BLOCKED |
| P2.N5 | Yukawa / masses | BLOCKED | BLOCKED |
| P2.N6 | gauge kinetic / couplings | BLOCKED | BLOCKED |


Зафіксований історичний реєстр: https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/docs/derivations/CST_DAO/PATH_STATUS.md

# 15. Шлях P3 — CFS / DA/O

**Математичний статус: `FINITE_EXACT[Pauli map]; UNDERDETERMINED[selection]; PHYSICAL_UNRESOLVED`.**

Скінченне джерело — операторне представлення CFS, а не неперервна система ферміонів. Для триточкового представлення Паулі алгебра має раціональну розмірність вісім і центр $K$. Код виводить матричні одиниці в колірному/$J$-комутанті Діксона та будує ін'єктивний гомоморфізм із $i\mapsto J_D$. Перевіряються циклічна коваріантність і співвідношення Паулі. Проте відображення визначене лише з точністю до спряження комутантом і знака $i$; дія та ваги CFS його не вибирають. [CFSToDAO_Coupling:9–17](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/topology/CFSToDAO_Coupling.java#L9-L17) [CFSToDAO_Coupling:35–52](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/topology/CFSToDAO_Coupling.java#L35-L52)

Цей додатний результат не усуває іншої перешкоди: звичайну ліву дію октоніонів на $\mathbb R^8\simeq\mathbb C^4$ не можна просто ототожнити з модулем спінової форми CFS сигнатури $(2,2)$ у заданому класі. Вкладення підалгебри Паулі не доводить повної октоніонної сумісності.

Оцінки мінімізувальних мір, рангу один і спінової розмірності два стосуються визначених просторів мір. Вони не задають кіральності або кількості фізичних поколінь. Вкладення CFS в алгебру Альберта належить P9, а не додається до P3 заднім числом. Некомутативна мінімізувальна міра, фізично допустима дія матерії та неперервна динаміка залишаються відкритими.

Точні історичні рядки критеріїв (Session70; не нове рішення S122; дослівні первинні назви):

| Gate | Scope | Author | All extensions |
|---|---|---|---|
| P3.N1 | chiral fermion carrier | BLOCKED | BLOCKED |
| P3.N2 | gauge group, global form, hypercharge | BLOCKED | CONDITIONAL |
| P3.N3 | three families | BLOCKED | BLOCKED |
| P3.N4 | one Higgs doublet | BLOCKED | BLOCKED |
| P3.N5 | Yukawa / masses | BLOCKED | BLOCKED |
| P3.N6 | gauge kinetic / couplings | BLOCKED | BLOCKED |


Зафіксований історичний реєстр: https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/docs/derivations/CFS_DAO/PATH_STATUS.md

# 16. Шлях P4 — CDT / Two-Tier

**Математичний статус: `FINITE_EXACT[operator/selector]; OBSTRUCTED[full embedding]; PHYSICAL_UNRESOLVED`.**

Скінченна база CDT поєднується зі справжнім носієм Two-Tier раціональної розмірності 128. Його добутки, інволюція та ліві/праві дії відрізняються від точного мультиплікативного вкладення в асоціативну ціль. Останнє виключене аргументом асоціатора з §11. Ранні чотиризначні сигнатури є історичними контролями, а не найсильнішою наявною конструкцією. [CdtTwoTierDerivation:1–100](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/numbers/bridges/CdtTwoTierDerivation.java#L1-L100) [TwoTierNativeChirality:10–22](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/representation/TwoTierNativeChirality.java#L10-L22)

Обчислення власної кіральності знаходить центральну симетричну інволюцію в комутанті повної лівої дії: з точністю до знака це перестановка ярусів $R_u$. Образи двох ідемпотентів мають раціональний ранг 64. Конкретне діагональне за ярусами колірне підняття сумісне зі слабкою дією на одній половині. Інше колірне підняття цієї властивості не має. Такі вибори треба відрізняти від пізнішої обмеженої перешкоди вектороподібності; назва «кіральність» не робить будь-яке представлення фізичним представленням Вейля.

P4 має змістовну математику операторних оболонок і селекторів без запозичення пари Альберта P7. Реалістичні заряди, вибраний фізичний кіральний модуль, динаміка джерела та неперервна границя не виведені. Тести обмеженого мосту не підтверджують спростоване повне вкладення.

Точні історичні рядки критеріїв (Session70; не нове рішення S122; дослівні первинні назви):

| Gate | Scope | Author | All extensions |
|---|---|---|---|
| P4.N1 | chiral fermion carrier | BLOCKED | BLOCKED |
| P4.N2 | gauge group, global form, hypercharge | BLOCKED | CONDITIONAL |
| P4.N3 | three families | BLOCKED | BLOCKED |
| P4.N4 | one Higgs doublet | BLOCKED | BLOCKED |
| P4.N5 | Yukawa / masses | BLOCKED | BLOCKED |
| P4.N6 | gauge kinetic / couplings | BLOCKED | BLOCKED |


Зафіксований історичний реєстр: https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/docs/derivations/CDT_TWOTIER/PATH_STATUS.md

# 17. Шлях P5 — CST / Two-Tier

**Математичний статус: `FINITE_CONTROL + DECLARED_INPUT; OBSTRUCTED[full embedding]; PHYSICAL_UNRESOLVED`.**

Базові дані — інваріанти причинного порядку та явні скінченні інцидентні/віконні конструкції. Загальний `CSTTwoTierConstruction` приймає необов'язкове лінійне кодування. Без нього виникає `UNRESOLVED`; сама лінійна ін'єктивність не доводить точності представлення. Інваріантність щодо перенумерації, сумісність зі згортанням та індукована симетрія потребують відповідних дій і переплітача. [CSTTwoTierConstruction:9–32](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/topology/CSTTwoTierConstruction.java#L9-L32)

Історичний реєстр містить один гомоморфізм скінченного вікна та відбиття ромбів для заданих малих порядків. Їхнє відображення симетрії $\mathbb Z_2$ є математичним результатом, але не повним представленням причинної множини та не виведенням Стандартної моделі. Ранній чотиризначний міст явно неточний. Вищі відображення інцидентних модулів залишаються зобов'язанням.

Спільна перешкода асоціатора Two-Tier стосується повного мультиплікативного вкладення, але не заперечує задане скінченне лінійне відображення. Йорданові об'єкти тут не встановлені. Порівняння внутрішніх алгебр не задає лоренцових полів, поколінь, потенціалу Гіґґса чи калібрувальної кінетики. Еквівалентність із P4, P2 або P8 не доведена.

Точні історичні рядки критеріїв (Session70; не нове рішення S122; дослівні первинні назви):

| Gate | Scope | Author | All extensions |
|---|---|---|---|
| P5.N1 | chiral fermion carrier | BLOCKED | BLOCKED |
| P5.N2 | gauge group, global form, hypercharge | BLOCKED | CONDITIONAL |
| P5.N3 | three families | BLOCKED | BLOCKED |
| P5.N4 | one Higgs doublet | BLOCKED | BLOCKED |
| P5.N5 | Yukawa / masses | BLOCKED | BLOCKED |
| P5.N6 | gauge kinetic / couplings | BLOCKED | BLOCKED |


Зафіксований історичний реєстр: https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/docs/derivations/CST_TWOTIER/PATH_STATUS.md

# 18. Шлях P6 — CFS / Two-Tier

**Математичний статус: `FINITE_EXACT[Pauli operator map]; FROZEN/HISTORICAL; PHYSICAL_UNRESOLVED`.**

Триточкове представлення Паулі відображає $s_k$ у $i\otimes q_k\otimes1$ справжньої коефіцієнтної алгебри Two-Tier, а $i$ — у її комплексну одиницю. Образи лежать у лівому ядрі асоціативності, тому матриці лівого множення справді представляють цю асоціативну підалгебру на раціональному носії розмірності 128. Довільні неструктуровані операторні дані такого відображення автоматично не отримують. [CFSToTwoTierOperatorMap:9–31](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/topology/CFSToTwoTierOperatorMap.java#L9-L31)

Цей результат не виводить граничного відображення, переплітача згортання чи вибраного вакууму: відповідні методи явно залишаються невизначеними. Реєстр указує, що функціонали CFS, сталі на унітарних орбітах, не можуть вибрати неінваріантний граничний стан у заданому класі. Великі простори переплітачів означають неєдиність, а не канонічне згортання. Повне мультиплікативне вкладення Two-Tier і далі має перешкоду.

Історичне замороження P6 — рішення про пріоритет, а не теорема відсутності математики. Його скінченний операторний зміст зберігається. Власна йорданова пара, фізичний функтор полів Вейля, три покоління, вакуум Гіґґса та неперервна динаміка не встановлені.

Точні історичні рядки критеріїв (Session70; не нове рішення S122; дослівні первинні назви):

| Gate | Scope | Author | All extensions |
|---|---|---|---|
| P6.N1 | chiral fermion carrier | BLOCKED | BLOCKED |
| P6.N2 | gauge group, global form, hypercharge | BLOCKED | CONDITIONAL |
| P6.N3 | three families | BLOCKED | BLOCKED |
| P6.N4 | one Higgs doublet | BLOCKED | BLOCKED |
| P6.N5 | Yukawa / masses | BLOCKED | BLOCKED |
| P6.N6 | gauge kinetic / couplings | BLOCKED | BLOCKED |


Зафіксований історичний реєстр: https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/docs/derivations/CFS_TWOTIER/PATH_STATUS.md

# 19. Шлях P7 — CDT / EJP

**Математичний статус: `FINITE_EXACT + CONDITIONAL_PROVED; LOCAL_SM_DERIVED_OVER[B89_scoped + e_A1 + o]; PHYSICAL_UNRESOLVED`.**

P7 розміщує справжню пару Альберта пошарово над скінченною причинною тріангуляцією. Потрійний добуток перерізів поточковий; інцидентність бази, обернення, усереднення та подрібнення перевіряються окремо. Перестановка бази не є антилінійним обміном $\kappa$. Усереднення загалом не зберігає добутку. Вибраний напівперсів носій Альберта є бі-Келі, після чого локальний ланцюг позначеної пари будує представлену алгебру Стандартної моделі. [Session69CausalJordanPaths:12–18](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session69CausalJordanPaths.java#L12-L18) [Session69CausalJordanPaths:64–108](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session69CausalJordanPaths.java#L64-L108)

Нові розробки P7 використовують власні конфігурації чистих спінорів, кліффордові та поляризаційні відображення, інцидентність і породжені модулі. Циклічний носій S118 не вибирається вимогою рангу три. S120–S122 зберігають усі коефіцієнти та явно обчислюють витік операторів, умови сертифіката знака і відмінність початкової та позначеної ізотропії. Це додатні результати, залежні від джерела, але вони не задають фізичної геометрії, канонічної зв'язності або повного фізичного ототожнення полів і області.

Локальний і глобальний фізичний статуси різні. STRICT лишається `SM_STRUCT_CONDITIONAL_GRAPH_ONLY[P*]`. Перехід йорданового рангу $3\to2$ не означає просторову редукцію без окремого мосту. AD-150 та AD-229 не закриті; прогалини P8/P9 не заповнюються аналогією з P7.

Точні історичні рядки критеріїв (Session70; не нове рішення S122; дослівні первинні назви):

| Gate | Scope | Author | All extensions |
|---|---|---|---|
| P7.N1 | chiral fermion carrier | BLOCKED | CONDITIONAL |
| P7.N2 | gauge group | BLOCKED | CONDITIONAL |
| P7.N3 | three families | BLOCKED | BLOCKED |
| P7.N4 | Higgs / EWSB | BLOCKED | BLOCKED |
| P7.N5 | Yukawa | BLOCKED | CONDITIONAL |
| P7.N6 | gauge kinetic (continuum) | BLOCKED | BLOCKED |


Зафіксований історичний реєстр: https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/docs/derivations/CDT_EJP/PATH_STATUS.md

# 20. Шлях P8 — CST / EJP

**Математичний статус: `FINITE_EXACT[fibres/maps]; UNDERDETERMINED[selector]; PHYSICAL_UNRESOLVED`.**

P8 приєднує пару Альберта до елементів скінченної причинної множини незалежно від P2, P5 та P7. Звуження до індукованої підмножини є гомоморфізмом пари. Автоморфізми порядку переставляють шари. Натомість сума реберних операторів повинна задовольняти повну коефіцієнтну умову гомоморфізму; ромб дає порушення, яких може не мати ланцюг. Існування причинного оператора Гріна як матриці не робить його йордановим автоморфізмом. [Session69CausalJordanPaths:1–224](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session69CausalJordanPaths.java#L1-L224) [Session70CausalEJP:1–243](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session70CausalEJP.java#L1-L243)

Сам порядок не вибирає єдиного трипотента. Початкові контролі дають різні інваріантні діагональні вибори для тієї самої множини. Пізніші мінімуми інваріантних функціоналів зберігають виродження виняткової симетрії та репера. Результати щодо бі-Келі у вибраній вершині доступні лише умовно, а не як поля, виведені з порядку.

Структурозберігальна еквівалентність CST і CDT не встановлена. Частка впорядкованих пар і сталий йорданів ранг шару — різні величини. Лоренцові/спінові поля, три фізичні покоління, вакуум Гіґґса та неперервна калібрувальна дія не доведені. Нові теореми P7 не зараховуються P8 без відсутнього відображення.

Точні історичні рядки критеріїв (Session70; не нове рішення S122; дослівні первинні назви):

| Gate | Scope | Author | All extensions |
|---|---|---|---|
| P8.N1 | chiral fermion carrier | BLOCKED | CONDITIONAL |
| P8.N2 | gauge group | BLOCKED | CONDITIONAL |
| P8.N3 | three families | BLOCKED | BLOCKED |
| P8.N4 | Higgs / EWSB | BLOCKED | BLOCKED |
| P8.N5 | Yukawa | BLOCKED | CONDITIONAL |
| P8.N6 | gauge kinetic (continuum) | BLOCKED | BLOCKED |


Зафіксований історичний реєстр: https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/docs/derivations/CST_EJP/PATH_STATUS.md

# 21. Шлях P9 — CFS / EJP

**Математичний статус: `FINITE_EXACT[Jordan embeddings]; UNDERDETERMINED[unit/minimizer]; PHYSICAL_UNRESOLVED`.**

Джерело — скінченна модель ермітових операторів. Вибір октоніонної одиниці $e_k$ вкладає комплексний ермітів носій $3\times3$ у раціональну конструкцію Альберта. Вкладення зберігає йорданів добуток; різні одиниці дають різні образи. Дія джерела не вибирає одиницю автоматично. Збіг слідових і нормових тотожностей не перетворює всі функціонали абсолютних значень спектра на поліноміальні йорданові інваріанти. [Session69CausalJordanPaths:1–224](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session69CausalJordanPaths.java#L1-L224) [Session70CausalEJP:1–243](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session70CausalEJP.java#L1-L243)

Оператори $L_x$ і $[L_x,L_y]$ принципово різні: йорданові оператори множення не обов'язково є диференціюваннями, тоді як відповідні комутатори задають внутрішні диференціювання. Скінченні мінімуми на ідемпотентах можуть лишатися виродженими щодо виняткової симетрії. Нижчий алгебричний ранг нульового простору Пірса не дає фізичного двовимірного граничного носія.

Отже, P9 має справжнє йорданове вкладення та скінченний інваріантний/варіаційний зміст. Вибраний джерелом трипотент, фізичне ототожнення 16-станових полів, три покоління й неперервна динаміка не доведені. Відображення Паулі P3 і представлення через ядро асоціативності P6 є іншими конструкціями та сюди не підставляються.

Точні історичні рядки критеріїв (Session70; не нове рішення S122; дослівні первинні назви):

| Gate | Scope | Author | All extensions |
|---|---|---|---|
| P9.N1 | chiral fermion carrier | BLOCKED | CONDITIONAL |
| P9.N2 | gauge group | BLOCKED | CONDITIONAL |
| P9.N3 | three families | BLOCKED | BLOCKED |
| P9.N4 | Higgs / EWSB | BLOCKED | BLOCKED |
| P9.N5 | Yukawa | BLOCKED | CONDITIONAL |
| P9.N6 | gauge kinetic (continuum) | BLOCKED | BLOCKED |


Зафіксований історичний реєстр: https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/docs/derivations/CFS_EJP/PATH_STATUS.md

# 22. Еквівалентність шляхів і заборони перенесення

Пара перерізів над скінченною базою має вигляд $V\otimes K^B$. Для матриць бази $A,B_-$ умова гомоморфізму включає

$$A_{xv}(B_-)_{xw}A_{xu}=\delta_{v=w=u}A_{xv}.$$

Її отримують підстановкою трьох перерізів, зосереджених у вершинах. Код перевіряє всі коефіцієнти. Перестановки та звуження можуть зберігати пару, тоді як усереднення й суми кількох ребер загалом не зберігають. Тому довільний лінійний оператор джерела не є автоматично морфізмом йорданової пари. [Session69CausalJordanPaths:12–60](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session69CausalJordanPaths.java#L12-L60)

Тотожність внутрішнього множника DA/O стосується лише нього. Вона не зіставляє коланцюговий оператор Дірака CDT із запізнювальним оператором CST. Вкладення CFS у координати Альберта не ототожнює мінімізувальну міру з локальною подією P7. Статус `IMPORTED_PROVED_MAP` стосується лише справді збереженої структури. Фізична еквівалентність усіх дев’яти шляхів не встановлена.

![Геометрії та незалежні залежності шляхів; фізичне завершення не передається.](figures/nine_path_dependencies.png)

# 23. Мости від Йордана до Кліффорда й теорії представлень

Міст S110 починається зі справжньої пари бі-Келі та чистого вакууму. Його анулятор $L$ має розмірність п’ять. Будується ізотропний дуальний репер народження $R$ із $L^TFR=I$, $R^TFR=0$; 32 мономи народження діють на вакуум. Парна й непарна матриці мають ранг 16. Для кожного кліффордового генератора перевіряються обидва кіральні переплітання — це сильніше за збіг розмірностей. [Session110JordanBridge:10–24](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session110JordanBridge.java#L10-L24)

Протилежну градацію пари ототожнюють через невироджене білінійне слідове спарювання; $\kappa$ не підставляється замість нього. Впорядкована детермінантна секція тривіалізує пряму, яка не зобов’язана бути глобально канонічною. Фокові порівняння S116 локальні й залежать від виборів. Ізоморфізм модулів не задає фізично допустимого функтора полів або глобальної спінової структури. [Session110Polarization:1–82](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session110Polarization.java#L1-L82) [Session116Fock:6–36](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session116Fock.java#L6-L36)

# 24. D5/A2, породжені фактори й централізатори

S106 будує фактор за допущеною зовнішньою параболічною підалгеброю та порівнює його з наявним кліффордовим/локальним модулем. Кратності отримано з цього фактора; це не означає їхнього власного вибору фізичним джерелом. S110–S111 додають градуйовані відображення й централізатори, а не новий перепис виняткових типів. [Session106Parabolic:1–103](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session106Parabolic.java#L1-L103) [Session106Generated:1–49](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session106Generated.java#L1-L49) [Session110Centralizer:1–26](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session110Centralizer.java#L1-L26)

Фіксація D5 не фіксує всіх центральних компонентів вкладення. S110 залишає повні параметри центрального образу й перевіряє необхідні та достатні рівняння дужок. Нормування має виводитися зі справжніх дужок, а не підбиратися до цілі. Успішне зовнішнє розширення має статус `CONDITIONAL_PROVED`; воно не закриває AD-229 і не доводить походження трьох фізичних поколінь. [Session110Graded:98–110](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session110Graded.java#L98-L110) [Session111Equivalence:1–69](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session111Equivalence.java#L1-L69)



| Носій | Поле / розмірність | Математичний зміст | Фізична межа |
|---|---|---|---|
| Альберт | Q; 27 | ермітові октоніонні матриці | не поле простору-часу |
| бі-Келі | K; 16 | виняткова йорданова пара | потрібне позначення / дійсна форма |
| S⁺ | K; 16 | парна зовнішня алгебра п’яти напрямів | потрібні лоренцові дані |
| Hom(W,S⁺) | K; 16r | справжня циклічна оболонка | r не дорівнює числу поколінь без теореми |
| поле S120 | K; nq | усі непарні коефіцієнти | q і оснащення задані |

# 25. Взаємодія, вибір і редукція джерела: S105–S115

S105 надає типізований доступ до умовних теорем. S106 будує форми, рівняння прямих, коефіцієнтні стрілки, породжені фактори й спуск на заданих презентаціях. S107 відрізняє повний простір операторів першого порядку для фіксованого підняття від скалярних редукцій і доводить натуральність змін реперів. S108 розгортає прийняті орбітальні множники й переносить локуси, не видаючи повторне розв’язання іншої задачі за ту саму. [Session107OperatorFamily:1–106](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session107OperatorFamily.java#L1-L106) [Session108FamilyFluctuations:1–69](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session108FamilyFluctuations.java#L1-L69)

S109 задає коланцюгову інцидентність, центральний носій і кратність джерела. S110 додає поляризацію, нормальні/деформаційні послідовності, йорданів міст і градуйовані відображення. S111–S112 розглядають взаємодію, редукцію, прапори джерела та діагностичні кліффордові канали. S113 класифікує допустимі локальні оператори на оснащених полях. S114–S115 будують модулі пар джерела, позначені факторизаційні шари й напівлінійні стрілки. Це різні об’єкти, а не нові фізичні аксіоми. [Session109CentralSupport:1–24](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session109CentralSupport.java#L1-L24) [Session112SourceFlag:1–109](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session112SourceFlag.java#L1-L109) [Session114FactorizationFibres:1–52](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session114FactorizationFibres.java#L1-L52) [Session115SemilinearTail:1–76](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session115SemilinearTail.java#L1-L76)

Додаток індексує кожен новий клас цих груп. Діагностична оболонка можливих коефіцієнтів не є автоматично фізично допустимим простором взаємодій. Відбір за бажаною кількістю полів змінив би напрям логічного висновку.

# 26. Лоренцова структура й простір-час

`Session113Lorentz` — лоренців словник і умовна конструкція асоційованих полів, а не функтор від джерела до простору-часу. S116 поєднує внутрішню Clifford10 із заданою Lorentz4. Чотирнадцять генераторів $\gamma_{10}\otimes1$ і $\Gamma_{10}\otimes\gamma_L$ задають оснащене порівняння Spin$(11,3)$. Додатна повна половина розкладається як $(16,2_L)+(\overline{16},2_R)$. Це не чотиривимірний спінор Майорани–Вейля. [Session113Lorentz:1–45](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session113Lorentz.java#L1-L45) [Session116D7:25–39](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session116D7.java#L25-L39)

Сумісне з джерелом кліффордове порівняння явно змінює переплітач для узгодження двох дійсних структур; воно не доводить рівності старих структур. Поточковий оператор перших струменів потребує заданих калібрувальної й спінової зв’язностей та чотирьох похідних в ортонормованому репері. Це не глобальний $D_{\mathrm{CDT}}$, не замкнена область диференціального оператора й не виведення лоренцової сигнатури з насичення. [Session116SourceClifford:32–61](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session116SourceClifford.java#L32-L61)

# 27. Повна скінченна ферміонна дія S120

Нехай $n$ — кількість справжніх міток джерела, $q>0$ — задана коефіцієнтна розмірність. Позамасовий непарний носій має $nq$ генераторів. У вершині $v$ оператор $J_v\psi=M_v\bar\psi$ задовольняє $M_v\bar M_v=\pm I$; ермітова форма $G_v$ має $M_v^\dagger G_vM_v=\bar G_v$. Локальні репери включення $X_v$ оборотні; блоки $D_{vw}$ можуть бути нелокальними. [Session120SourceFermionAction:20–45](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session120SourceFermionAction.java#L20-L45)

Точна конвенція реалізації:

$$B_{vw}=M_v^\dagger G_vD_{vw},\qquad H_{vw}=\alpha(B_{vw}-B_{wv}^{T}),$$
$$S_F=\tfrac12\sum_{v,w}\psi_v^TH_{vw}\psi_w=\alpha\sum_{v,w}\psi_v^TB_{vw}\psi_w.$$

Транспонування, а не ермітове спряження в кососиметричному гессіані, випливає з незалежних ґрассманових генераторів. Спряження вже входить у $B$. Стягнення профілю є конгруенцією за справжнім рухомим включенням, а не лише стисканням $D$. Код окремо обчислює витоки $D$ і $J$, тому стягнення дії можливе навіть без обмеження операторів. [Session120SourceFermionAction:55–102](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session120SourceFermionAction.java#L55-L102)

Сингулярний спуск зберігає нульові нормальні множники під час часткового виключення. Ядро оператора чи невидимий скалярний напрям не вилучаються мовчки з позамасового простору полів. [Session120SingularFermionDescent:1–74](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session120SingularFermionDescent.java#L1-L74) [Session120ScalarActionRadical:1–64](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session120ScalarActionRadical.java#L1-L64)

![Від початкових міток до модуля та оснащеної дії; число поколінь не дорівнює автоматично рангу.](figures/source_to_module.png)

# 28. Локальна алгебра та модуль Стандартної моделі

Ланцюг бі-Келі задає компактну внутрішню алгебру, перший стабілізатор сліду/променя й другий стабілізатор сліду Пірса/променя. За сформульованих умов вибраної позначеної пари остаточна локальна алгебра представлена як $\mathfrak{su}(3)\oplus\mathfrak{su}(2)\oplus\mathfrak u(1)$. Спільні проєктори Пірса дають шість нееквівалентних секторів розмірностей $1,1,2,3,3,6$, разом 16. Власні значення центра задають відношення гіперзарядів; назви частинок є наступним ототожненням. [BiCayleyStandardModelChain:10–20](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/BiCayleyStandardModelChain.java#L10-L20) [BiCayleyStandardModelChain:141–212](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/BiCayleyStandardModelChain.java#L141-L212)

Локальний статус P7 обмежений `B89_scoped + e_A1 + o`. Справжнє ребро, його орієнтація та алгебричне прочитання позначення — гіпотези. S122 показує, що збереження двох початкових неортогональних променів може не давати старого позначеного представлення. Це уточнює тлумачення джерела, не скасовуючи точного алгебричного результату.

Обчислення центрального ядра встановлює фактор $\mathbb Z_6$ для заданого компактного представлення та інтегрального кола. Воно не виводить фізичного глобального розшарування, усіх допустимих зарядів або єдиної калібрувальної групи на ще не побудованому просторі-часі. [BiCayleyStandardModelChain:213–240](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/BiCayleyStandardModelChain.java#L213-L238)

# 29. Кіральність, гіперзаряд і умови аномалій

Звичайне лівовейлівське позначення локального модуля — $(Q,u^c,d^c,L,e^c,\nu^c)$ з $6Y=(1,-4,2,-3,6,0)$ і розмірностями $(6,3,3,2,1,1)$. Конвенція знака залежить від орієнтації, яку тут не виведено. Точні зважені суми дають $\operatorname{Tr}Y=\operatorname{Tr}Y^3=0$. Змішані неабелеві сліди потребують справжніх матриць генераторів, а не лише таблиці розмірностей.

S121 обчислює

$$\ell_a=\operatorname{Tr}(\Gamma T_a),\qquad A_{abc}=\operatorname{Tr}(\Gamma T_a\{T_b,T_c\}).$$

Задане комплексно-лінійне градуювання має $\Gamma^2=I$ та комутує з усіма генераторами. Тотожності Ворда й симетрія кубічного тензора перевіряються алгебрично. Нуль локального тензора не доводить відсутності глобальних аномалій, правильності пфаффіанових множників, граничного припливу чи узгодженості на не-Spin тлі. [Session121GradedAnomalies:6–38](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session121GradedAnomalies.java#L6-L38)

У S107 є окремий аргумент через розширення для конкретного представлення за умов звичайного Spin-тла та зв’язного фактора. Він не випливає з S121 і не є глобальною теоремою для кожного кандидата. [Session107GlobalAnomaly:1–35](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session107GlobalAnomaly.java#L1-L35)

# 30. Походження сімей і кількість поколінь

S118 справді породжує конструкцію з джерела. Для початкових $p_v\in S^+$ визначено $W=\operatorname{span}\{p_v\}$, $r=\dim W$. Співвідношення рядків і опорні ретракції ототожнюють циклічний модуль з $\operatorname{Hom}(W,S^+)$. Кратність обчислюється, а не запитується. Оцінювання на мітках використовує справжнє включення профілю. [Session118GeneratedSource:6–45](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session118GeneratedSource.java#L6-L45)

Теорема не ототожнює $r$ із числом фізичних поколінь. У фіксованому каталозі шістнадцяти джерел ранги різні; CX-LINE4 має ранг два. Параболічна кратність, компоненти джерела, розмірність ядра та спектральний індекс — інші інваріанти. Триплікація за мітками Картана чи відповідність «одна пряма на зірку» не замінює теореми вибору трьох еквівалентних фізично допустимих сімей.

Залежний від репера носій історій і відсутність спільного сімейного множника не усуваються натуральністю скінченних стрілок. `UNDERDETERMINED[C_ext ∪ C_label]` не закривається одним прикладом рангу три. AD-229 забороняє імпортувати відсутню індукцію із зовнішньо вибраної цілі E8. [Session109SourceMultiplicity:1–68](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session109SourceMultiplicity.java#L1-L68) [Session117CartanFamily:1–44](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session117CartanFamily.java#L1-L44)

# 31. Скалярний сектор / Гіґґс та історичний аудит

Репозиторій містить справжню скалярну математику й старі заглушки. `HiggsRepresentationDerivation` повертає `true` без обчислення трьох заявлених предикатів. `HiggsSymmetryBreaking.getVacuumManifold` повертає порожній список. Це `QUARANTINED`, а не теореми про Гіґґса. Подібний `DAOHiggsDirectionDerivation` справді перевіряє ранг лінійної оболонки, комутатор і належність заданій метрично-кососиметричній оболонці, але вимагає заданого оператора Дірака. Образ комутатора не є повним простором флуктуацій спектральної трійки. [HiggsRepresentationDerivation:31–56](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/numbers/HiggsRepresentationDerivation.java#L31-L56) [HiggsSymmetryBreaking:27–34](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/numbers/HiggsSymmetryBreaking.java#L27-L34) [DAOHiggsDirectionDerivation:38–85](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/numbers/DAOHiggsDirectionDerivation.java#L38-L85)

Окремий `mathematics/numbers/HiggsSectorDerivation.java` лежить поза `groupimp/src/main/java` і самою наявністю не стає виробничим доказом. Пізніші скалярні орбіти й колірно-фіксовані модулі — справжні операції. Вони відрізняють представлення, кільце інваріантів і заданий ненульовий дублет від вибраних фізичних потенціалу та вакууму. [HiggsSectorDerivation:1–87](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/mathematics/numbers/HiggsSectorDerivation.java#L1-L87) [Session106Scalar:1–39](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session106Scalar.java#L1-L39) [Session107ScalarOrbit:1–37](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session107ScalarOrbit.java#L1-L37)

Історичні записи P1 містять кілька дублетів і вироджені спектральні мінімуми в заданому класі. Перейменування мінімуму на «електрослабке порушення» цих перешкод не усуває. Повний потенціал і вибір вакууму залишаються відкритими.

# 32. Кінетика й калібрувальна динаміка

`GaugeDynamicsAnalysis.deriveConnection` і `computeCurvature` повертають порожні списки; `constructKineticTerm` — нульову матрицю $1\times1$; `getCouplingConstant` — одиницю без виведення. Це не підтвердження фізичної динаміки. [GaugeDynamicsAnalysis:29–72](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/numbers/GaugeDynamicsAnalysis.java#L29-L72)

Інші класи містять змістовну скінченну динаміку: квадратичні форми кривини CDT, голономну фрустрацію згортання, канонічні рівняння рухомого вакууму та коваріантність кінетики перших струменів. Їхні гіпотези різні. `RunningVacuumDynamics` відтворює заданий феноменологічний анзац і перевіряє розмірності, але не виводить коефіцієнтів із йорданової структури. Негативний результат перенесення згортання обмежений указаними класом і шарами. [RunningVacuumDynamics:11–36](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/topology/RunningVacuumDynamics.java#L11-L36) [FoldTransportDynamics:8–38](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/topology/FoldTransportDynamics.java#L8-L38)

`CONNECTION_NO_GO_SCOPED[label-edge fold transport]` залишається чинним. Задані графові зв’язки S122 — інша оснащена конструкція, а не нова назва старої відсутньої фізичної зв’язності. Скінченні спектральні моменти також не є асимптотикою теплового ядра або неперервною дією Янга–Міллса.

# 33. Області джерела й варіаційний спуск S117–S119

S117 будує фур’є-/згортальні відображення в умовній області джерела. S118 породжує циклічний модуль і справжній образ стрілки. S119 відрізняє збереження області від простого стискання. Для включення $I$, ретракції $RI=1$ та $P=IR$ оператор $D$ обмежується тоді й лише тоді, коли

$$(1-P)DI=0;\qquad D_{\mathrm{red}}=RDI.$$

Без нульового витоку $RDI$ є лише стисканням. Умова захищена перевіркою `restrict`. [Session117FoldDescent:1–89](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session117FoldDescent.java#L1-L89) [Session118SourceDescent:1–129](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session118SourceDescent.java#L1-L129) [Session119SourceDomain:96–119](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session119SourceDomain.java#L96-L119)

Квадратична дія водночас допускає стягнення за $I$ навіть за витоку $D$. Стаціонарне виключення має сильніші умови, особливо для виродженого нормального блока. Струмені S119 зберігають похідні, тому диференціювання зсуває індекс без факторіала й змінює парність. Це не будує глобальної гільбертової області, не доводить фізичного допуску профілів і не обмежує позамасові поля нормальними нульовими модами. [Session119VariationalDescent:1–127](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session119VariationalDescent.java#L1-L127) [Session119SourceFoldJets:1–72](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session119SourceFoldJets.java#L1-L72)

# 34. Симетрія тієї самої дії S121

Спільне обчислення використовує ту саму афінну непарну дію S120, усі задані дійсні скаляри, кінетичну матрицю та повний поліноміальний потенціал. Дійсна розмірність простору невідомих — $2nq^2+s^2$: дійсні/уявні частини локальних комплексних генераторів і дійсне скалярне змішування. Розв’язуються повні коефіцієнтні рівняння, а не запитується тип алгебри Лі. [Session121ActionSymmetry:7–36](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session121ActionSymmetry.java#L7-L36)

Ядро лише дії задає інваріантність базового й афінних непарних гессіанів, скалярної кінетики та потенціалу. Строге ядро додатково зберігає $D$, $J$, спарювання і профіль. Рівняння $X^TH_0+H_0X=0$, $X^\dagger G+GX=0$, $M\bar X-XM=0$ різні. Обчислюються замкненість, дужки, Якобі й інваріантна слідова форма. Додатна форма засвідчує компактний тип у представленні, а не фізичне калібрування. [Session121ActionSymmetry:39–101](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session121ActionSymmetry.java#L39-L89)

Це інфінітезимальні лінійні симетрії. Інтегрування зв’язної матричної групи потребує належного продовження поля. Повна скінченна група, зокрема її незв’язні компоненти, є окремою задачею й не випливає лише з ядра Лі.

# 35. S122: перекриття, графовий оператор Вільсона та власна ізотропія

## 35.1 Сертифікований знак і оператор перекриття

На справжньому повному скінченному джерелі $H_W=\gamma(D_W-mI)$ є $G$-самоспряженим; $G>0$, $\gamma^2=I$, $\gamma^\sharp=\gamma$. Раціональний поліном дає $\epsilon=p(H_W)$, причому перевіряються

$$\epsilon^2=I,\quad\epsilon^\dagger G=G\epsilon,\quad[H_W,\epsilon]=0,\quad GH_W\epsilon>0.$$

Подібність через $G^{1/2}$ робить $H_W$ ермітовим. Комутуюча самоспряжена інволюція $\epsilon$ діагоналізується на кожному спектральному підпросторі; додатність примушує її власне значення збігатися зі знаком ненульового власного значення $H_W$. Отже, це єдиний спектральний знак. Невдача одного раціонального сертифіката не доводить відсутності знака чи оператора перекриття. [Session122OverlapSource:40–54](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session122OverlapSource.java#L40-L54)

Для $a>0$, $D=(I+\gamma\epsilon)/a$ і $\widehat\gamma=\gamma(I-aD)=-\epsilon$ маємо

$$\gamma D+D\gamma=aD\gamma D,\qquad D^\sharp=\gamma D\gamma,$$
$$\widehat\gamma^2=I,\quad D\widehat\gamma=-\gamma D,\quad[D,D^\sharp]=0.$$

Це наслідки множення інволюцій. Звичайне антикомутування не підмінює тотожність Ґінспарґа–Вільсона. Градуювання області $\widehat\gamma$ й цілі $\gamma$ різні. Скінченний індекс дорівнює

$$\frac{\operatorname{Tr}\gamma-\operatorname{Tr}\epsilon}{2}=\operatorname{Tr}\!\left[\gamma\left(I-\frac{aD}{2}\right)\right]=\operatorname{Tr}(\gamma|_{\ker D}).$$

Остання рівність випливає з нормального спектрального розкладу: внесок дають лише нульові моди. Це не фізична кількість поколінь. Дія перебудовується за $M^\dagger GD$ S120 з тими самими батьківськими об’єктами; заміна координат переносить усе оснащення. [Session122OverlapSource:55–99](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session122OverlapSource.java#L55-L97)

## 35.2 Графова конструкція Вільсона

Для заданих ізометричних зв’язків $U_e:K^q_t\to K^q_s$, додатних ваг $w_e$, метрик кінців і сумісних градуювань

$$(B\psi)_e=\psi_s-U_e\psi_t,\quad W_e=w_eG_s,\quad L=G^{-1}B^\dagger WB.$$

Непарний коефіцієнт $C_e$ є $G_s$-самоспряженим і антикомутує з $\gamma_s$. Прямий блок $Q_{st}\mathrel{+}=w_eC_eU_e$, зворотний $Q_{ts}\mathrel{+}=-(w_eC_eU_e)^\sharp$ з метриками відповідних кінців. Тому $Q^\sharp=-Q$, $\{Q,\gamma\}=0$, $L^\sharp=L$, $[L,\gamma]=0$ та $\langle\psi,L\psi\rangle_G=\lVert B\psi\rVert_W^2\ge0$. Покладаємо $D_W=Q+rL$, $r\ge0$. [Session122ConnectionWilson:21–42](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session122ConnectionWilson.java#L21-L42) [Session122ConnectionWilson:61–77](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session122ConnectionWilson.java#L61-L77)

За $R=rL-mI$ обов’язково зберігається

$$H_W^2=(R-Q)(R+Q)=R^2-Q^2+[R,Q].$$

Комутування $L$ і $Q$ не припускається. Остовний ліс виражає паралельні перерізи як $Ez$ у кореневих змінних. Залишкові голономії задають $Zz=0$, отже $\ker L=\ker B=E\ker Z$. Паралельні ендоморфізми — спільні комутанти заданих голономій, а не автоматично фізична калібрувальна алгебра. [Session122ConnectionWilson:78–115](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session122ConnectionWilson.java#L78-L115) [Session122ConnectionWilson:126–129](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session122ConnectionWilson.java#L126-L127)

## 35.3 Власні стабілізатори точок, променів і оболонки

На відміну від заданих графових зв’язків, власна конструкція використовує початкові чисті спінори та 45 початкових компактних генераторів D5:

$$\mathfrak g_p=\{X:Xp_v=0\},\quad\mathfrak g_r=\{X:Xp_v\in Kp_v\},\quad\mathfrak g_W=\{X:XW\subset W\}.$$

Променева умова еквівалентна збереженню проєктора анулятора чистого спінора у векторному представленні. Характери мають $Xp_v=i\lambda_v(X)p_v$, $\ker\lambda=\mathfrak g_p$; неортогональні мітки мають однакові характери. Ранг обмежений компонентами графа Грама, не графа джерела. [Session122NativeIsotropy:26–45](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session122NativeIsotropy.java#L26-L45)

На $\operatorname{Hom}(W,S^+)$ дія $L_X(C)=XC-CX_W$ відмінна від старої лише лівої дії. Її слід — $-16\operatorname{Tr}_W X_W$. Для CX-LINE4 розмірності точкового, променевого та оболонкового стабілізаторів — $11/12/15$. На першому ребрі початкове, ортогоналізоване й позначене прочитання дають $12/13/12$, перетин має розмірність 11. Центральні інваріанти:

$$\frac{\operatorname{Tr}Z^4}{(\operatorname{Tr}Z^2)^2}=\frac7{48}\ne\frac{19}{120}.$$

Вони не змінюються за заміни базису представлення чи ненульового масштабування центра, тому представлені кандидати нееквівалентні. Це не виключає інших фізичних прочитань і не вибирає природну калібрувальну групу. [Session122NativeIsotropy:47–50](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session122NativeIsotropy.java#L47-L50) [Session122NativeIsotropy:66–79](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session122NativeIsotropy.java#L66-L79)

# 36. Що справді виведено

Найсильніші результати — точні алгебричні носії, структурні тензори й відображення; умовний локальний ланцюг алгебри/модуля Стандартної моделі; справжні циклічні модулі джерела; повні скінченні стягнення дій і діагностики сумісності; оснащені конструкції перекриття/Вільсона з незалежним відтворенням коефіцієнтів. Вибрані універсальні наслідки доведено в додатку. Відмінність початкового й позначеного представлень — додатний точний результат.

Їхні області різні. Спільні йорданові тотожності діють для тієї самої сертифікованої пари. Вибраний локальний ланцюг P7 не стає теоремою про джерело P8/P9 без морфізму. Загальні оснащення S120–S122 можуть споживати допущене джерело, але не доводять канонічного походження оснащень у всіх дев’яти геометріях.

Фізичний статус лишається `UNRESOLVED_ACTUAL_SOURCE[PHYSICAL_GEOMETRY_WILSON_DOMAIN_FIELDS_J_GLOBAL_SOURCE_COMPARISON]`. Історичні STRICT, SPLIT_ALL, LOCAL, CASCADE збережено окремо; вони не зводяться до відсотка «виведеної Стандартної моделі».

# 37. Керівні рішення й невирішені зобов’язання

Чинні перенесені відповіді: AD-224 “YES — retain the default”; AD-225 “SOURCE_CONDITIONAL”; AD-226 “SEQUENTIAL CORE RETAINED”; AD-227 “FIXED-ATLAS RECONCILIATION REQUIRED”; AD-228 “REPORT BOTH; ADOPT NEITHER”; AD-229 “NO IMPORTED E8 INDUCTION”. AD-230–237 забороняють передчасне прийняття закону оновлення, спектрального прапора, універсального переносника та метричного/тензорного ототожнення; контрольована незалежно обґрунтована ревізія дозволена. Точний текст і межі відтворено в додатку за закоміченим реєстром S120.

AD-150 залишається задачею для фіксованих $(A,J)$: додавання $D$ до перевірки незвідності не усуває інваріантної сімейної прямої на початковій стадії. Усунення оснащення лише із завершеного S не доведено. Умовні передумови каскаду не стали новими фізичними законами. У досліджених поточних матеріалах новішого призначення AD-238 не знайдено; це не твердження про невидиме листування.

Відкриті глобальна геометрія/область джерела, вибрані джерелом зв’язність, оператор Вільсона та $J$, лоренц-сумісний функтор фізично допустимих полів, три покоління, повний скалярний потенціал/вакуум, юкавські взаємодії й аромати, глобальні аномалії та неперервна квантова теорія поля. Це не одна відсутня стрілка.



| Зобов’язання | Статус | Чого бракує |
|---|---|---|
| Фізична геометрія / глобальна область | UNDERDETERMINED | власний функтор джерела й допустимість |
| Калібрувальна зв’язність | OBSTRUCTED / DECLARED_INPUT | новий доведений механізм поза старою забороною |
| Три покоління | UNDERDETERMINED | теорема фізичного сімейного вибору |
| Гіґґс / аромати | CONDITIONAL / OPEN | потенціал, вакуум, юкавські коефіцієнти |
| Неперервна КТП | OPEN | гранична теорія та квантова узгодженість |

# 38. Спростовність і розрізнювальні перевірки

Реконструкцію можна спростувати точним контрприкладом або порушенням походження. Потрібно перевіряти, чи стрілка зберігає саме ту структуру, чи стабілізатор використовує початковий або позначений об’єкт, чи повне представлення має заявлений центральний характер і чи конгруенція дії витримує неунітарний рухомий репер. Хибні знакові сертифікати й підміни представлень однакової розмірності мають відхилятися, а не проєктуватися на прийнятну відповідь.

Фізична спростовність потребує незалежно визначених передбачень, областей і спостережуваних величин. Скінченні тотожності не передбачають виміряних мас чи числа поколінь. Динаміка стає перевірною після фіксації параметрів і правил допустимості без підгонки бажаного алгебричного виходу. Невдача обмеженої конструкції не доводить неможливості будь-якого майбутнього завершення CCDR.

# 39. Перевірка, відновлення джерел та обмеження

Нове незалежне відтворення Python за закоміченим експортом перекриття дає 287 матричних рівностей, 25 760 елементів і 585 перевірок. Відтворення графової конструкції Вільсона дає 967 рівностей, 19 232 елементи та 1 442 перевірки. Відтворення власної ізотропії дає 1 781 рівність, 74 111 елементів, 34 764 перевірки та дев’ять відхилених пошкоджень. Решта негативних контролів наведена в остаточному звіті. Числа не підсумовуються: пізніші перевірники повторно використовують арифметику й контролі.

Історичні Java-протоколи містять тести перекриття та 110 регресій, успішні 29 тестів continuation1 і 18 тестів continuation2. Це не нові запуски Maven. Java/Maven тут відсутні; весь модуль, CI, Lean і Java8 не запускалися. Раніше весь модуль досяг 434 тестів/46 класів за 1 800 секунд і завершився тайм-аутом; попередня помилка купи також не перетворюється на успіх через окремі проходження.

CCDR v7.10 і Synthesis v3.9 відновлено з наданих DOCX. Synthesis §21.2 описує семистадійний обчислювальний ланцюг, а не виконане доведення всіх переходів. Названі супровідні DOCX і старий TeX-рукопис як первинні файли цього разу не відновлені; їхнє існування не заперечується. Повідомлені в запиті твердження з них залишаються неперевіреними історичними даними. Каталог широкий, але семантично не вичерпний. Готовність до подання у видання не заявляється.

# 40. Висновок

Реалізація підтримує значну програму точної виняткової/йорданової алгебри, умовної теорії представлень і скінченної математики дій джерела. Вона не підтримує твердження, що повну фізичну Стандартну модель виведено дев’ятьма еквівалентними шляхами. Шляхи мають різні геометрії, морфізми й перешкоди; EJP — реалізована парна основа, а не декоративна назва.

Математичний зміст зберігається найкраще, коли кожна стрілка має свій справжній статус: конструкція, коефіцієнтна теорема, умовне вкладення, скінченне відтворення або фізичне ототожнення. Видання надає читабельні двомовні документи й відтворювані записи, явно залишаючи відкритими вичерпну семантичну перевірку та недоступні перевірки інструментарію.

# Бібліографія та правила посилань

[B1] J. C. Baez, “The Octonions”, *Bulletin of the American Mathematical Society* 39 (2002), 145–205. DOI 10.1090/S0273-0979-01-00934-X. OpenAlex указує онлайн-рік 2001; рік журнального випуску — 2002.

[B2] N. Jacobson, *Structure and Representations of Jordan Algebras*, AMS Colloquium Publications 39, 1968. DOI 10.1090/coll/039.

[B3] O. Loos, *Jordan Pairs*, Lecture Notes in Mathematics 460, Springer, 1975. DOI 10.1007/BFb0080843.

[B4] P. H. Ginsparg, K. G. Wilson, “A remnant of chiral symmetry on the lattice”, *Physical Review D* 25 (1982), 2649–2657. DOI 10.1103/PhysRevD.25.2649.

[B5] H. Neuberger, “Exactly massless quarks on the lattice”, *Physics Letters B* 417 (1998), 141–144. DOI 10.1016/S0370-2693(97)01368-3.

[B6] Rakovskyi Dmytro, *CCDR v7.10*, наданий DOCX, §§1.1–1.2, 3, 3.7. [B7] Rakovskyi Dmytro, *Synthesis v3.9*, наданий DOCX, §§21.2, 21.9. Це версійні авторські рукописи, а не перевірені зовнішні публікації. Хеші та обмеження відновлення наведено в `SOURCE_MANIFEST.json` і `REPRODUCTION.md`.

Усі посилання на реалізацію прив’язані до точного коміту та рядків. Таке посилання доводить походження, але не незалежну перевірку змісту. Неперевірені бібліографічні записи для заповнення прогалин не вигадувалися.
