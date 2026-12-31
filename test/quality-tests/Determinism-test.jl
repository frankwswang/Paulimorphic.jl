using Test
using Paulimorphic
using Paulimorphic: evalMagnitude, combine, sortStrings!
using Paulimorphic: adaptAdd, adaptMul, finishNeumaierSum, neumaierSum

#> Bit-reproducibility checks of the determinism guarantees of Paulimorphic: for identical 
#> labeled inputs, the functions below must return identical outputs on every platform 
#> (operating system, CPU, hardware FMA availability, word size) and, where documented, 
#> independently of the order in which the inputs are listed or stored. Every expected 
#> value is a fixed constant obtained from an independent re-implementation of the same 
#> formulas evaluated with exact IEEE-754 arithmetic (one correctly rounded operation at a 
#> time, no contraction), not from a run on any particular machine. Hence, a failure on one 
#> machine points at a platform-dependent code path (e.g., `abs(::Complex)`, whose last bit 
#> depends on `Core.Intrinsics.have_fma`), a storage-order dependence, or a changed 
#> accumulation order. The constants are tied to the implemented algorithms: a deliberate 
#> change of an algorithm must regenerate them.

#> Exercise the generic binary floating-point methods with known exact inputs.
struct TestBinaryFloat <: AbstractFloat
    value::Float64
end

Base.:(==)(x::TestBinaryFloat, y::TestBinaryFloat) = x.value == y.value
Base.:-(x::TestBinaryFloat) = TestBinaryFloat(-x.value)
Base.:+(x::TestBinaryFloat, y::TestBinaryFloat) = TestBinaryFloat(x.value + y.value)
Base.isfinite(x::TestBinaryFloat) = isfinite(x.value)
Base.exponent(x::TestBinaryFloat) = exponent(x.value)
Base.precision(x::TestBinaryFloat) = precision(x.value)
Base.ldexp(x::TestBinaryFloat, k::Integer) = TestBinaryFloat(ldexp(x.value, k))
Base.BigInt(x::TestBinaryFloat) = BigInt(x.value)

@testset "Determinism Test" begin

@testset "Storage order of custom binary floating-point contributions" begin
    T = TestBinaryFloat
    h = PauliSum([pauli"I", pauli"X", pauli"Y", pauli"Z"], T(1))
    fill!(h.str, pauli"X")
    #> Only the first order permits adjacent cancellation. The last has a tiny residue.
    d = 0x1p-70
    for (y, expected) in (((1, -1, d, -d), true), ((1, d, -1, -d), true),
                          ((1, d, -1, -d/2), false))
        h.coeff .= complex.(T(0), T.(y))
        @test isHermitian(h) == expected
    end
end

@testset "isHermitian storage order" begin
    h = PauliSum(Float64, [pauli"I", pauli"X", pauli"Y", pauli"Z"])
    fill!(h.str, pauli"X")
    for x in (0.0, eps(2.0^-54))
        c = (1.0im, 2.0^-54 * im, -1.0im, complex(0, x - 2.0^-54))
        for i in 1:4, j in 1:4, k in 1:4
            (i == j || j == k || k == i) && continue
            h.coeff .= (c[i], c[j], c[k], c[10-i-j-k])
            @test isHermitian(h) == iszero(x)
        end
    end
end

@testset "Stable string ties and coefficient keys" begin
    for n in (1, 65)
        #> Keep the identities of equal strings observable across both sorting paths.
        x1, x2, x3 = ntuple(_->PauliStr(n, symX), 3)
        z = PauliStr(n, symZ)
        strs = [x1, z, x2, x3]
        coeffs = [1.0, 7.0, -1.0, 1.0]
        sortStrings!(strs, coeffs, false)
        @test all(map(===, strs, [z, x1, x2, x3]))
        @test coeffs == [7.0, 1.0, -1.0, 1.0]

        #> Equal magnitudes are resolved by value. Fully tied keys remain stable.
        sortStrings!(strs, coeffs)
        @test all(map(===, strs, [z, x2, x1, x3]))
        @test coeffs == [7.0, -1.0, 1.0, 1.0]
        coeffs .= (1.0, 0.0, -0.0, 0.0)
        sortStrings!(strs, coeffs)
        @test isequal(coeffs, [1.0, -0.0, 0.0, 0.0])
    end
end

@testset "Phase and site grouping in isHermitian" begin
    #> The first phase negates typemin(T) for fixed-width integers. At eight bits,
    #> rounding the stored BigFloat before testing would change 257 to 256.
    for T in (Int64, Int128, BigInt, BigFloat)
        h = PauliSum(T, [pauli"I", pauli"X", pauli"Y"])
        a = if T === BigFloat
            BigFloat(-257; precision=64)
        elseif T === BigInt
            -(big(1) << 127)
        else
            typemin(T)
        end
        b = a + one(T)
        strs = [pauli"-iX", pauli"XI", PauliStr(pauli"iX", 65)]
        setprecision(BigFloat, 8) do
            for d in (-1, -2)
                coeffs = [complex(a), complex(zero(T), b), complex(T(d))]
                for i in 1:3, j in 1:3
                    i == j && continue
                    perm = [i, j, 6-i-j]
                    h.str .= strs[perm]
                    h.coeff .= coeffs[perm]
                    @test isHermitian(h) == (d == -1)
                end
            end
        end
    end
end

@testset "Product merging and scaling" begin
    #> I, Z, X, Y. Each output string collects four products, including phases.
    strs = [pauli"I", pauli"Z", pauli"X", pauli"Y"]
    a = PauliSum(strs, [1.0, 2.0, 3.0, 4.0])
    b = PauliSum(strs, [5.0, 6.0, 7.0, 8.0])
    for orderA in (1:4, 4:-1:1), orderB in (1:4, 4:-1:1)
        a.str .= strs[orderA]
        a.coeff .= orderA
        b.str .= strs[orderB]
        b.coeff .= orderB .+ 4
        h = a * b
        @test h.str == strs
        @test Tuple(h.coeff) === (70.0 + 0.0im, 16.0 - 4.0im, 22.0 + 8.0im, 28.0 - 4.0im)
    end

    #> The same contributions as the wide-range constructor test reach the
    #> constructor through differently ordered scalar and operator products.
    h = PauliSum(Float64, [pauli"II", pauli"ZI", pauli"XI", pauli"YI", pauli"IZ"])
    fill!(h.str, pauli"X")
    wide = [2.0^54, -2.0^54, 1.0, 2.0^-53, 2.0^-60]
    unit = PauliSum([pauli"X"], 1.0)
    for order in (1:5, 5:-1:1, [1, 3, 5, 4, 2])
        h.coeff .= wide[order]
        for result in (h * 1.0, combine([h]), combine(last, Float64, [h]))
            @test only(result.str) == pauli"X"
            @test only(result.coeff) === complex(1.0)
        end
        result = h * unit
        @test only(result.str) == pauli"I"
        @test only(result.coeff) === complex(1.0)
    end

    #> Each real product rounds before subtraction. Contraction can give -2^(-2k).
    for (T, k) in ((Float16, 6), (Float32, 13), (Float64, 27))
        x, y = complex(T(1 + 2.0^-k), one(T)), complex(T(1 - 2.0^-k), one(T))
        h = PauliSum([pauli"X"], x)
        @test only((h * y).coeff) === complex(zero(T), T(2))
        @test only(scale!(h, y).coeff) === complex(zero(T), T(2))
    end

    #> Multiplication at eight bits rounds 3 * 257 to 772. Rounding the input
    #> first would produce 768. Both paths must preserve the original operand.
    setprecision(BigFloat, 8) do
        h = PauliSum([pauli"X"], 257.0)
        @test only((h * big(3)).coeff) == 772
        @test only(scale!(h, big(3)).coeff) === complex(772.0)
    end
end

@testset "adaptAdd and adaptMul reproducibility" begin
    #> Built-in IEEE scalars and their complex pairs are isbits values. `===`
    #> checks the type and exact encoding, including each component's NaN bits.
    #> A raw arithmetic NaN can have any sign and payload. Demand specific raw
    #> bits only for paths that copy the input, such as multiplication by true.
    function modes(f, a, b, expected, copied=nothing)
        raw = f(a, b, false)
        raw_ok = if copied === nothing
            typeof(raw) === typeof(expected) && isequal(raw, expected)
        else
            raw === copied
        end
        raw_ok && f(a, b) === expected && f(a, b, true) === expected
    end

    #> Reference encodings are independent of the implementation under test
    formats = ((Float16, 0x7e00), (Float32, 0x7fc00000),
               (Float64, 0x7ff8000000000000))

    @testset "IEEE $T" for (T, bits) in formats
        z, u, inf = zero(T), one(T), T(Inf)
        U = typeof(bits)
        q = reinterpret(T, bits)
        neg = reinterpret(T, bits | (one(U) << (8sizeof(U) - 1)) | U(0x2a))
        sn = reinterpret(T, reinterpret(U, inf) | one(U))
        w = complex(u, neg)

        #> Opting out must actually skip normalization
        @test modes(adaptAdd, neg, false, q, neg) &&
              modes(adaptAdd, false, neg, q, neg)
        @test modes(adaptMul, neg, true, q, neg) &&
              modes(adaptMul, true, neg, q, neg)
        @test modes(adaptAdd, u, w, complex(u+u, q), complex(u+u, neg)) &&
              modes(adaptAdd, w, u, complex(u+u, q), complex(u+u, neg))
        @test modes(adaptMul, w, true, complex(u, q), w) &&
              modes(adaptMul, true, w, complex(u, q), w)
        @test all(x -> modes(adaptAdd, x, u, q) && modes(adaptMul, u, x, q),
                (neg, -neg, sn, -sn))

        #> Test NaNs generated by scalar arithmetic and by each stage of a
        #> complex product: in every case the unaffected component must survive
        @test modes(adaptAdd, inf, -inf, q) && modes(adaptMul, z, inf, q)
        @test modes(adaptAdd, complex(-z, inf), complex(-z, -inf), complex(-z, q)
                    ) &&
              modes(adaptAdd, complex(inf, u), complex(-inf, u), complex(q, u+u))
        @test modes(adaptMul, complex(inf, z), complex(z, u), complex(q, inf))
        @test modes(adaptMul, complex(inf, inf), complex(u, u), complex(q, inf)) &&
              modes(adaptMul, complex(inf, inf), complex(u, -u), complex(inf, q))
        @test modes(adaptMul, u, complex(z, -inf), complex(z, -inf)) &&
              modes(adaptMul, complex(u, z), complex(z, -inf), complex(q, -inf))

        #> The inner call must normalize before false copies the sign: a negative
        #> NaN supplied as an operand still produces negative zero directly
        @test adaptMul(adaptMul(z, inf), false) === z &&
              adaptMul(false, adaptAdd(inf, -inf, true)) === z &&
              adaptMul(adaptMul(neg, true, false), false) === -z
        @test adaptMul(adaptAdd(w, u), false) === complex(z, z) &&
              adaptMul(false, adaptAdd(w, u, false)) === complex(z, -z)
        @test modes(adaptMul, neg, false, -z) &&
              modes(adaptMul, false, -inf, -z) &&
              modes(adaptMul, inf, Int8(0), q)

        #> Gradual underflow, ties to even, and signed zero
        s, half = nextfloat(z), T(0.5)
        @test modes(adaptAdd, s, s, nextfloat(s)) &&
              modes(adaptAdd, floatmin(T), -prevfloat(floatmin(T)), s)
        @test modes(adaptMul, -s, half, -z) &&
              modes(adaptMul, s, T(1.5), nextfloat(s)) &&
              modes(adaptMul, s, u, s)

        #> (1+d)(1-d) = 1-d^2 rounds to 1 before cancellation
        d = ldexp(u, -(precision(T) ÷ 2 + 2))
        a, b = u+d, u-d
        @test modes(adaptMul, complex(a, u), complex(b, u), complex(z, u+u)) &&
              modes(adaptMul, complex(u, a), complex(u, b), complex(z, u+u))
        @test modes(adaptMul, complex(a, -u), complex(u, b), complex(u+u, z)) &&
              modes(adaptMul, complex(-u, a), complex(b, u), complex(-u-u, z))
    end

    @testset "Promotion and encodings" begin
        #> A promoted NaN need not retain its original payload in raw mode
        @test modes(adaptAdd, 1.0, complex(2.0f0, -NaN32), complex(3.0, NaN)) &&
              modes(adaptAdd, complex(2.0f0, -NaN32), 1.0, complex(3.0, NaN))
        @test modes(adaptMul, 0.0f0, complex(Inf, -1.0), complex(NaN, -0.0)) &&
              modes(adaptMul, complex(Inf, -1.0), 0.0f0, complex(NaN, -0.0))
        @test modes(adaptAdd, 1.0, complex(2.0f0, -0.0f0), complex(3.0, -0.0))

        #> All 65,536 encodings in one assertion
        @test all(0x0000:0xffff) do bits
            x = reinterpret(Float16, bits)
            expected = (bits & 0x7fff) > 0x7c00 ? 0x7e00 : bits
            reinterpret(UInt16, adaptMul(x, true)) == expected &&
            reinterpret(UInt16, adaptMul(x, true, false)) == bits &&
            reinterpret(UInt16, imag( adaptAdd(false, complex(Float16(0), x))
                                     )) == expected &&
            reinterpret(UInt16, imag(adaptAdd(false, complex(Float16(0), x), false)
                                     )) == bits
        end
    end
end

@testset "NaN components of completed Neumaier sums" begin
    for (T, bits) in ((Float16, 0x7e00), (Float32, 0x7fc00000),
                      (Float64, 0x7ff8000000000000))
        q = reinterpret(T, bits)
        n = -reinterpret(T, bits | one(bits))
        z = zero(T)
        @test finishNeumaierSum(n, z) === q
        @test finishNeumaierSum(complex(-z, n), complex(z, n)) === complex(-z, q)
        @test neumaierSum([T(Inf), -T(Inf)]) === q

        #> An identity phase still returns a new sum with canonical NaN components.
        raw = PauliSum([pauli"X"], one(T))
        raw.coeff[begin] = complex(n, -z)
        @test only((raw * PhaseFactor(0)).coeff) === complex(q, -z)
        for vals in ([q, n], [n, q], [n])
            h = PauliSum(fill(pauli"X", length(vals)), vals)
            c = only(h.coeff)
            @test c === complex(q, z)
            @test adaptMul(c, false) === complex(z, z)
        end
    end
end

#> Both branches of `Base.Math._hypot` (Julia 1.12, no-rescaling regime), which 
#> `abs(::ComplexF64)` dispatches to by `Core.Intrinsics.have_fma`. Since `fma` is exact on 
#> every machine (software fallback) and `a*b + c` is never contracted, both values can be 
#> computed anywhere, whereas `abs(c)` only equals the branch selected by the local 
#> hardware.
function hypotBranch(x::Float64, y::Float64, useFMA::Bool)
    ax, ay = abs(x), abs(y)
    ay > ax && ((ax, ay) = (ay, ax))
    ay <= ax * sqrt(eps(Float64) / 2) && return ax
    if useFMA
        h = sqrt(fma(ax, ax, ay * ay))
        hsq = h * h
        axsq = ax * ax
        h -= (fma(-ay, ay, hsq - axsq) + fma(h, h, -hsq) - fma(ax, ax, -axsq)) / (2h)
    else
        h = sqrt(ax * ax + ay * ay)
        if h <= 2ay
            delta = h - ay
            h -= (delta * (delta - 2 * (ax - ay)) + ax * (2delta - ax)) / (2h)
        else
            delta = h - ax
            h -= (delta * delta + (ay * (4delta - ay) + 2delta * (ax - 2ay))) / (2h)
        end
    end
    h
end

#> The same labeled graph with another internal layout of its adjacency sets: reversed 
#> edge insertion order, then a rehash of every set
function relayout(g::StrictGraph)
    h = StrictGraph(countVertices(g), reverse(listEdges(g)))
    foreach(s -> sizehint!(s, 4 * length(s) + 16), h.adjacency)
    h
end

#> Generic coefficients whose `abs` differs between FMA and non-FMA hardware, one per 
#> correction branch of `evalMagnitude`
cx = 0.23665594309283294 + 0.03906366194959983im
cy = 0.3050071890346679 + 0.30436799247744367im
cxMagnitude = 0.2398583020995329  #> `evalMagnitude(cx)`; `abs(cx)` is 1 ulp larger with FMA
cyMagnitude = 0.43089356018346203 #> `evalMagnitude(cy)`; `abs(cy)` is 1 ulp larger with FMA

@testset "evalMagnitude is bitwise reproducible" begin
    for (c, golden, fmaValue) in ((cx, cxMagnitude, 0.23985830209953293), 
                                  (cy, cyMagnitude, 0.4308935601834621))
        x, y = reim(c)
        @test hypotBranch(x, y, true) == fmaValue != hypotBranch(x, y, false) == golden
        @test evalMagnitude(c) === golden
        #> Symmetries of the formula: identical bits for every sign flip and swap
        @test evalMagnitude(complex(-x, y)) === evalMagnitude(complex(x, -y)) === golden
        @test evalMagnitude(complex(y, x)) === evalMagnitude(complex(-y, -x)) === golden
    end

    #> Rescaled regimes (no spurious overflow or underflow of the squared components)
    @test evalMagnitude(1.5e300 + 0.7e300im) === 1.655294535724685e300
    @test evalMagnitude(3e-300 + 2e-300im) === 3.6055512754639895e-300

    #> Single precision follows the same formula in `Float32` arithmetic
    @test evalMagnitude(0.2366559f0 + 0.03906366f0im) === 0.23985827f0
    @test evalMagnitude(0.41982356f0 + 0.3570103f0im) === 0.5510973f0
end

@testset "PauliSum: canonical term order" begin
    #> Strings are ordered by site count, weight, highest differing site, and phase, and 
    #> every phase is absorbed into the coefficient
    strs = [pauli"IX", pauli"-ZI", pauli"iYI", pauli"II", pauli"XI", pauli"IZ"]
    h = PauliSum(strs, 1.0)
    golden = [pauli"II" => 1.0 + 0.0im, pauli"ZI" => -1.0 + 0.0im, 
              pauli"XI" => 1.0 + 0.0im, pauli"YI" => 0.0 + 1.0im, 
              pauli"IZ" => 1.0 + 0.0im, pauli"IX" => 1.0 + 0.0im]
    @test listTerms(h) == golden
    @test isCanonical(h, true)
    @test PauliSum(reverse(strs), 1.0) == PauliSum(strs[[4, 1, 6, 3, 2, 5]], 1.0) == h
    h2 = canonicalize!(deepcopy(h))
    @test h2.str == h.str && h2.coeff == h.coeff

    #> Equal strings are ordered by `(evalMagnitude(c), real(c), imag(c))` when their 
    #> coefficients are considered by `sortStrings!`, which fixes the accumulation order 
    #> within each run of equal strings in the merge of the constructor (not observable 
    #> through the merged value of a two-term run, since a single compensated addition is 
    #> symmetric in its operands): the two coefficients below tie in magnitude, so the real 
    #> parts decide, whereas `abs(cx)` on FMA hardware exceeds `abs(c2)` and would put `c2` 
    #> first
    c2 = complex(cxMagnitude)
    strs3, coeffs3 = [pauli"X", pauli"X"], [c2, cx]
    sortStrings!(strs3, coeffs3)
    @test coeffs3 == [cx, c2]
end

@testset "PauliSum: permutation-invariant merging of equal strings" begin
    #> With a wide dynamic range, plain left-to-right summation depends on the order of 
    #> the terms; the constructor accumulates every run of equal strings in the canonical 
    #> order with Neumaier summation, so the result depends only on the multiset of terms 
    #> and has the same bits everywhere. (The exact sum is 1 + 2^-53 + 2^-60; the pinned 
    #> value is what the compensated sum in the canonical order returns, not the correctly 
    #> rounded sum, which Neumaier summation does not guarantee for such a dynamic range.)
    wide = [2.0^54, -2.0^54, 1.0, 2.0^-53, 2.0^-60]
    @test foldl(+, wide) != foldl(+, reverse(wide))
    golden = PauliSum([pauli"X"], [1.0])
    for perm in ([1, 2, 3, 4, 5], [5, 4, 3, 2, 1], [1, 3, 4, 2, 5], [4, 5, 1, 2, 3])
        @test PauliSum(fill(pauli"X", 5), wide[perm]) == golden
    end

    #> Complex coefficients: both components are compensated, and the canonical order is 
    #> decided by `evalMagnitude` and then the real and imaginary parts
    cWide = [2.0^54 + 1.0im, -2.0^54 + 2.0^-53*im, 1.0 - 1.0im, 2.0^-53 + 2.0^-60*im, 
             2.0^-60 + 0.0im]
    goldenC = PauliSum([pauli"X"], [complex(1.0, 2.0^-53 + 2.0^-60)])
    for perm in ([1, 2, 3, 4, 5], [5, 4, 3, 2, 1], [3, 1, 5, 2, 4])
        @test PauliSum(fill(pauli"X", 5), cWide[perm]) == goldenC
    end

    #> `sumCoeffs` accumulates in the canonical term order, which the input order cannot 
    #> disturb (the strings below are listed in their canonical order)
    strs = [pauli"ZI", pauli"XI", pauli"YI", pauli"IZ", pauli"IX"]
    hw = PauliSum(strs, wide)
    @test hw == PauliSum(reverse(strs), reverse(wide)) && hw.coeff == wide
    @test sumCoeffs(hw) === 1.0 + 2.0^-52 + 0.0im
end

@testset "Cancellation of rounded Pauli term products" begin
    #> Each output string receives the same six contributions up to a phase. 
    #> Their exact sum before doubling is 2^(-60), even with two large 
    #> contributions tied in magnitude and opposite in sign.
    xs = [pauli"XIII", pauli"XZII", pauli"XIZI", pauli"XZZI",
          pauli"XIIZ", pauli"XZIZ", pauli"XIZZ", pauli"XZZZ"]
    zs = [pauli"ZIII", pauli"ZZII", pauli"ZIZI", pauli"ZZZI",
          pauli"ZIIZ", pauli"ZZIZ", pauli"ZIZZ", pauli"ZZZZ"]
    v = [2.0^-60, -2.0^52 - 2, -2.0^53, -3 * 2.0^52, 3 * 2.0^52, 3 * 2.0^52 + 2]
    a, b, c = PauliSum(xs[1:6], v), PauliSum(zs, 1.0), PauliSum(xs, 1.0)
    for _ in 1:2
        @test !checkCommute(a, b) && !checkCommute(b, a)
        @test !checkAntiCom(a, c) && !checkAntiCom(c, a)
        for (check, op) in ((checkCommute, b), (checkAntiCom, c))
            for t in (2.0^-59, 2.0^-58)
                @test check(a, op; normTolerance=t) == check(op, a; normTolerance=t) ==
                      (t == 2.0^-58)
            end
        end
        for (h, expected) in ((evalCommute(a, b), complex(0.0, -2.0^-59)),
                              (evalCommute(b, a), complex(0.0, 2.0^-59)),
                              (evalAntiCom(a, c), complex(2.0^-59, 0.0)),
                              (evalAntiCom(c, a), complex(2.0^-59, 0.0)))
            @test countStrings(h) == 8 && all(isequal(expected), h.coeff)
        end
        reverse!(a.str)
        reverse!(a.coeff)
    end
end

@testset "n-ary `+` and `combine`: one merge, invariant under permutation" begin
    s = pauli"X"
    h1, h2, h3 = PauliSum([s], [1.0]), PauliSum([s], [1e-17]), PauliSum([s], [-1.0])

    #> Explicitly associated binary chains round after every step (deterministic, but the 
    #> association decides the result)
    @test countStrings((h1 + h2) + h3) == 0
    @test countStrings((h1 + h3) + h2) == 1

    #> A chain of three or more terms is merged once, in the canonical order
    golden = PauliSum([s], [1e-17])
    @test h1 + h2 + h3 == h3 + h2 + h1 == h2 + h1 + h3 == golden
    @test (h1 + h2 + h3).coeff == [1.0e-17 + 0.0im]
    @test combine([h1, h2, h3]) == combine([h3, h1, h2]) == golden
    @test combine(Float64, [h2, h3, h1]) == golden
    @test s + h2 + h3 == h3 + s + h2 == golden #> Mixed `PauliStr`/`PauliSum` chains
end

@testset "Left association of PairedOrder products" begin
    #> Use scalar identities to isolate grouping from the fermionic relations.
    #> (0.1 * 0.2) * 0.3 rounds one ULP above 0.1 * (0.2 * 0.3).
    unit = PauliSum([pauli"I"], 1.0)
    factors = [PauliSum([pauli"I"], x) for x in (0.1, 0.2, 0.3)]
    sector = fill(unit, 3) => factors
    ids = ((1, 1), (2, 2), (3, 3))
    h = Paulimorphic.genNBodyOperator(PairedOrder(), (sector, sector), 
                                      (false, true, false), ids, false)
    @test only(h.str) == pauli"I"
    @test only(h.coeff) === complex(0x1.89374bc6a7efbp-8)
end

@testset "encodeElecHam: one compensated accumulation across all fragments" begin
    #> Same scenario as in the `Molecular.jl` unit tests: the identity coefficient collects 
    #> 1 and 2^-53 from the diagonal of the spin-1 one-body matrix and another 2^-53 from 
    #> the cross two-body tensor. Any scheme that rounds the spin-1 fragment on its own 
    #> returns 1 (a tie, rounded to even) and can never recover the lost 2^-53, even with a 
    #> compensated merge of the finalized fragments; one compensated accumulation over all 
    #> contributions returns the exact value 1 + 2^-52.
    enc3 = toDiracEnc(genJordanWignerEnc(3))
    hA = [2.0 0.0; 0.0 2.0^-52]
    gA = zeros(2, 2, 2, 2)
    hB = zeros(1, 1)
    gB = zeros(1, 1, 1, 1)
    gX = zeros(2, 2, 1, 1)
    gX[1, 1, 1, 1] = 2.0^-51
    golden = PauliSum([pauli"III", pauli"ZII", pauli"IZI", pauli"IIZ", pauli"ZIZ"], 
                      [1.0 + 2.0^-52, -1.0, -2.0^-53, -2.0^-53, 2.0^-53])
    @test encodeElecHam(NormalOrder(), enc3, (hA, gA), (hB, gB), gX) == golden
    @test encodeElecHam(PairedOrder(), enc3, (hA, gA), (hB, gB), gX) == golden
end

@testset "toMatrix: compensated accumulation of the entries in the canonical order" begin
    #> Every diagonal entry of a diagonal `h` collects all of its terms (with signs). With 
    #> a wide dynamic range, naive left-to-right summation loses the small terms (e.g., it 
    #> returns `2^-53` for the real part of the first entry below), whereas the compensated 
    #> accumulation in the canonical term order returns the pinned values regardless of the 
    #> input order (the strings below are listed in their canonical order)
    strs = [pauli"II", pauli"ZI", pauli"IZ", pauli"ZZ"]
    coeffs = [1.0 + 2.0^-53*im, 2.0^54 - 1.0im, -2.0^54 + 2.0^-60*im, 2.0^-53 + 1.0im]
    small = 2.0^-53 + 2.0^-60
    goldenDiag = [1.0 + small*im, 2.0^55 - 2.0im, -2.0^55 + small*im, 1.0 + 2.0im]
    golden = [i == j ? goldenDiag[i] : zero(ComplexF64) for i in 1:4, j in 1:4]
    #>> The reversed order of the Kronecker product only permutes the same entries
    goldenR = golden[[1, 3, 2, 4], [1, 3, 2, 4]]
    for perm in ([1, 2, 3, 4], [4, 3, 2, 1], [2, 4, 1, 3])
        h = PauliSum(strs[perm], coeffs[perm])
        @test Matrix(toMatrix(h)) == golden
        @test toMatrix!(zeros(ComplexF64, 4, 4), h) == golden
        @test Matrix(toMatrix(h, reverseKron=true)) == goldenR
    end
end

@testset "Rounded magnitude for curtail and exact comparison for edges" begin
    #> `cxMagnitude` is exactly on the threshold under `evalMagnitude`, whereas `abs(cx)` 
    #> on FMA hardware exceeds it
    h = PauliSum([pauli"X"], [cx])
    @test countStrings(curtail(h, cxMagnitude)) == 0
    @test countStrings(curtail(h, cxMagnitude; inclusive=true)) == 1
    @test countStrings(curtail(h, prevfloat(cxMagnitude))) == 1

    #> The exact squared magnitude lies strictly between the two squared bounds.
    #> Establish this independently of both the hardware and the norm comparison.
    Q = Rational{BigInt}
    lo, hi = cxMagnitude, nextfloat(cxMagnitude)
    @test Q(lo)^2 < Q(real(cx))^2 + Q(imag(cx))^2 < Q(hi)^2

    h2 = PauliSum([pauli"X", pauli"Z"], [cx, 1.0])
    a, b = indexTerm(h2, 1, false), indexTerm(h2, 2, false)
    for inclusive in (false, true)
        vertices, edges = getFrustrationInfo(h2, lo; inclusive)
        @test vertices == [pauli"Z", pauli"X"] && edges == [(1, 2)]
        @test isempty(last(getFrustrationInfo(h2, hi; inclusive)))
    end
    @test !checkCommute(a, b; normTolerance=lo)
    @test checkCommute(a, b; normTolerance=hi)
end

@testset "genRootGraph: fixed labeled outputs" begin
    #> Each case pins the labeled root graph and the vertex-edge correspondence of one 
    #> line graph, so that the outputs cannot silently depend on the iteration order of 
    #> the adjacency sets (which varies with the hashing of the vertex type, the word size, 
    #> and the insertion history). The inputs cover every initial branch of the labeling 
    #> (zero, one, two adjacent, two non-adjacent, and three shared neighbors of the basic 
    #> nodes) and the documented choices for the Whitney exceptions.
    cycle6 = StrictGraph(6, [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (1, 6)])
    triangle = StrictGraph(3, [(1, 2), (1, 3), (2, 3)])
    k4 = StrictGraph(4, [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)])
    octahedron = StrictGraph(6, [(1, 2), (1, 3), (1, 4), (1, 5), (2, 3), (2, 4), (2, 6), 
                                 (3, 5), (3, 6), (4, 5), (4, 6), (5, 6)])
    lK5 = StrictGraph(10, [(1, 2), (1, 4), (1, 5), (1, 6), (1, 7), (1, 9), (2, 4), 
                           (2, 5), (2, 6), (2, 8), (2, 10), (3, 5), (3, 6), (3, 7), (3, 8), 
                           (3, 9), (3, 10), (4, 7), (4, 8), (4, 9), (4, 10), (5, 6), 
                           (5, 9), (5, 10), (6, 7), (6, 8), (7, 8), (7, 9), (8, 10), 
                           (9, 10)])
    lMixed = StrictGraph(8, [(1, 3), (1, 5), (1, 8), (2, 4), (2, 6), (2, 7), (3, 7), 
                             (3, 8), (4, 6), (5, 8), (6, 7)])
    k5Edges = [(1, 2), (1, 3), (1, 4), (1, 5), (2, 3), (2, 4), (2, 5), (3, 4), (3, 5), 
               (4, 5)]
    cases = (
        #> C6 = L(C6): no shared neighbor of the basic nodes
        (cycle6, [(1, 2), (1, 4), (2, 3), (3, 5), (4, 6), (5, 6)], 
                 [(1, 2), (2, 3), (3, 5), (5, 6), (4, 6), (1, 4)]), 
        #> K3: one shared neighbor; the triangle (not the claw) is returned
        (triangle, [(1, 2), (1, 3), (2, 3)], [(1, 2), (2, 3), (1, 3)]), 
        #> K4 = L(K_{1,4}): two adjacent shared neighbors
        (k4, [(1, 2), (2, 3), (2, 4), (2, 5)], [(1, 2), (2, 3), (2, 4), (2, 5)]), 
        #> Octahedron = L(K4): two non-adjacent shared neighbors; one of the two valid 
        #> correspondences (its twin vertices 1 and 6 take the edges (1, 2) and (3, 4))
        (octahedron, [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)], 
                     [(1, 2), (2, 3), (1, 3), (2, 4), (1, 4), (3, 4)]), 
        #> A relabeled L(K5): three shared neighbors, one of them a cross node
        (lK5, k5Edges, [(1, 2), (2, 3), (4, 5), (1, 3), (2, 4), (2, 5), (1, 5), (3, 5), 
                        (1, 4), (3, 4)]), 
        #> A relabeled line graph of a 7-vertex root with a triangle, a bridge, and a cycle
        (lMixed, [(1, 2), (1, 3), (2, 3), (3, 4), (4, 5), (5, 6), (5, 7), (6, 7)], 
                 [(5, 6), (2, 3), (4, 5), (1, 2), (6, 7), (1, 3), (3, 4), (5, 7)]), 
    )
    for (g, rootEdges, labels) in cases
        n = countVertices(g)
        cache = fill((0, 0), n)
        ok, root = genRootGraph(g, cache)
        @test ok
        @test listEdges(root) == rootEdges
        @test cache == labels
        @test countVertices(root) == maximum(maximum, rootEdges)
        #> Another storage layout and another vertex type of the same labeled graph
        cache2 = fill((0, 0), n)
        ok2, root2 = genRootGraph(relayout(g), cache2)
        @test ok2 && root2 == root && cache2 == labels
        cache16 = fill((zero(Int16), zero(Int16)), n)
        ok16, root16 = genRootGraph(StrictGraph(Int16, g), cache16)
        @test ok16 && root16 == root && cache16 == labels
    end

    #> A non-line graph is returned as is, with the buffer untouched
    claw = StrictGraph(4, [(1, 2), (1, 3), (1, 4)])
    cacheClaw = fill((0, 0), 4)
    ok, returned = genRootGraph(claw, cacheClaw)
    @test !ok && returned === claw && all(==((0, 0)), cacheClaw)
end

end
