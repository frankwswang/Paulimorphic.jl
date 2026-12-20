using Test
using Paulimorphic: @pauli_str, PauliSum, countStrings, curtail
using Paulimorphic: neumaierStep, neumaierAdd, neumaierSum, evalMagnitude, extendType
using Paulimorphic: adaptAdd, adaptMul, adaptConj, adaptNeg, condNeg, toBitIntData
using Paulimorphic: checkEqual, checkNeg, checkConj, absorbResidue

@testset "Numerics.jl" begin
    @testset "`adaptAdd` and `adaptMul`" begin
        function agrees(f, op, a, b)
            actual, expected = f(a, b), op(a, b)
            typeof(actual) === typeof(expected) && isequal(actual, expected)
        end

        #> One assertion per ordered pair and operation, keep the component types intact
        function checkFourForms(f, op, a, b)
            z, w = complex(a, one(a)), complex(b, b)
            agrees(f, op, a, b) && agrees(f, op, a, w) &&
            agrees(f, op, z, b) && agrees(f, op, z, w)
        end

        @testset "Agreement with Base" begin
            ints = (false, true, Int8(2), Int16(3), Int32(4), Int64(5), Int128(6),
                    UInt8(2), UInt16(3), UInt32(4), UInt64(5), UInt128(6))
            for a in ints, b in ints
                @test checkFourForms(adaptAdd, +, a, b)
                @test checkFourForms(adaptMul, *, a, b)
            end

            for T in (Float16, Float32, Float64, BigFloat)
                vals = (false, -one(T), -zero(T), zero(T), one(T), T(-Inf), T(Inf), T(NaN))
                for a in vals, b in vals
                    @test checkFourForms(adaptAdd, +, a, b)
                    @test checkFourForms(adaptMul, *, a, b)
                end

                #> Real scaling and complex multiplication have different NaN behavior
                r = one(T)
                z = complex(zero(T), T(-Inf))
                @test agrees(adaptMul, *, r, z) && agrees(adaptMul, *, complex(r), z)
                w = complex(r, -zero(T))
                @test agrees(adaptAdd, +, r, w) && agrees(adaptAdd, +, complex(r), w)
            end

            setrounding(BigFloat, RoundNearest) do
                setprecision(BigFloat, 16) do
                    #> Premature conversion of 65537 to BigFloat loses its low bit
                    x, y = BigFloat(-65536), BigInt(65537)
                    for (a, b) in ((x, y), (y, x), (BigFloat(3), y), (1//3, 2//5),
                                (1//3, 0.5), (-0.0f0, 0.0), (Int8(-3), Float32(0.25)))
                        @test checkFourForms(adaptAdd, +, a, b)
                        @test checkFourForms(adaptMul, *, a, b)
                    end
                end
            end
        end

        @testset "Signed boundaries for $T" for T in (Int8, Int16, Int32, Int64, Int128)
            lo, hi = typemin(T), typemax(T)
            o, t, z = one(T), T(2), zero(T)
            @test adaptAdd(hi - o, o) === hi && adaptAdd(lo + o, -o) === lo
            @test adaptMul(hi, o) === hi && adaptMul(lo, o) === lo

            @test_throws OverflowError adaptAdd(hi, o)
            @test_throws OverflowError adaptAdd(lo, -o)
            @test_throws OverflowError adaptAdd(hi, complex(o))
            @test_throws OverflowError adaptAdd(complex(hi), true)
            @test_throws OverflowError adaptAdd(complex(z, lo), complex(z, -o))

            @test_throws OverflowError adaptMul(hi, t)
            @test_throws OverflowError adaptMul(lo, -o)
            @test_throws OverflowError adaptMul(t, complex(z, hi))
            @test_throws OverflowError adaptMul(complex(hi), t)
            @test_throws OverflowError adaptMul(complex(z, lo), im)
            #> All four products fit and only the final subtraction or addition overflows
            @test_throws OverflowError adaptMul(complex(hi, o), complex(o, -o))
            @test_throws OverflowError adaptMul(complex(hi, o), complex(o, o))
        end

        @testset "Promotion and intermediate overflow" begin
            h, u = typemax(Int16), UInt8(2)
            @test_throws OverflowError adaptAdd(h, u)
            @test_throws OverflowError adaptAdd(complex(u), complex(h))
            @test_throws OverflowError adaptMul(u, h)
            @test_throws OverflowError adaptMul(complex(h), complex(u))
            @test agrees(adaptAdd, +, typemax(UInt8), Int8(1))
            @test agrees(adaptMul, *, typemax(UInt8), Int8(2))

            #> The real subtraction combines `Int8(-128)` and `true`
            a = Complex{Union{Int8, Bool}}(typemin(Int8), true)
            @test_throws OverflowError adaptMul(a, complex(true, true))

            #> (16 + i)(8 + i) = 127 + 24i, but the intermediate `128` overflows `Int8`
            @test_throws OverflowError adaptMul(Complex{Int8}(16, 1), Complex{Int8}(8, 1))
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

                # All 65,536 encodings in one assertion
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

            #> Check numerical value, zero sign, precision and (where specified) NaN sign
            function checkBigMatches(x, expected, p)
                x isa BigFloat && precision(x) == p && isequal(x, expected) &&
                    (!isnan(x) || signbit(x) == signbit(expected))
            end

            #> Form exact sums/products as `BigInt` and round only the final answers
            function integerProbe(T)
                for p in (4, 8, 64, 128, 256)
                    failure = setprecision(BigFloat, p) do
                        for n in (T(17), typemin(T), typemax(T)), m in (-16, 3, 1025)
                            x = BigFloat(m; precision=64)
                            for (f, op) in ((adaptAdd, +), (adaptMul, *))
                                value = BigFloat(op(big(m), big(n)); precision=p)
                                # A negative float times integer zero has a negative zero.
                                expected = if f === adaptMul && (m < 0 && iszero(n))
                                    -zero(value)
                                else
                                    value
                                end
                                for (a, b) in ((x, n), (n, x)), 
                                      args in ((), (true,), (false,))
                                    actual = f(a, b, args...)
                                    if !checkBigMatches(actual, expected, p)
                                        return (; T, p, f, a, b, args, actual, expected)
                                    end
                                end
                            end
                        end
                        nothing
                    end
                    failure === nothing || return failure
                end
                nothing
            end

            @testset "Working precision and exact integer operands" begin
                setrounding(BigFloat, RoundNearest) do
                    for T in ( Int8,  Int16,  Int32,  Int64,  Int128, 
                              UInt8, UInt16, UInt32, UInt64, UInt128)
                        @test integerProbe(T) === nothing
                    end

                    for p in (8, 256)
                        setprecision(BigFloat, p) do
                            n = BigFloat(-NaN; precision=128)
                            x = BigFloat(1025; precision=128)
                            z = BigFloat(-0.0; precision=128)
                            expected = p == 8 ? 1024 : 1025
                            @test all(((), (true,), (false,))) do arg
                                checkBigMatches(adaptMul(x, true, arg...), expected, p) &&
                                checkBigMatches(adaptMul(true, x, arg...), expected, p) &&
                                checkBigMatches(adaptAdd(false, x, arg...), expected, p) &&
                                checkBigMatches(adaptAdd(z, Int128(0), arg...), -0.0, p)
                            end
                            @test checkBigMatches(adaptMul(n, false), -0.0, p) &&
                                  checkBigMatches(adaptMul(false, BigFloat(-Inf)), -0.0, 
                                                  p) &&
                                  checkBigMatches(adaptMul(BigFloat(Inf), Int8(0)), NaN, p)
                            @test checkBigMatches(adaptMul(adaptMul(BigFloat(Inf), 0), 
                                                           false), 0.0, p)
                            for (f, b) in ((adaptAdd, false), (adaptMul, true))
                                @test checkBigMatches(f(n, b), NaN, p) && 
                                      checkBigMatches(f(b, n, true), NaN, p) &&
                                      checkBigMatches(f(n, b, false), -NaN, p) && 
                                      checkBigMatches(f(b, n, false), -NaN, p)
                            end
                            #> Only the real component participates in the addition
                            w = complex(x, n)
                            @test all(((), (true,), (false,))) do args
                                r = adaptAdd(w, false, args...)
                                checkBigMatches(real(r), expected, p) &&
                                checkBigMatches(imag(r), args == (false,) ? -NaN : NaN, 128)
                            end
                            @test signbit(n) && precision(n) == 128 && 
                                                precision(x) == 128 && x == 1025
                        end
                    end

                    setprecision(BigFloat, 8) do
                        a, b = BigFloat(-256), BigFloat(3)
                        n = Int64(257)
                        @test checkBigMatches(adaptAdd(a, n), 1, 8) && 
                              checkBigMatches(adaptMul(n, b), 772, 8)
                        @test all(((), (true,), (false,))) do args
                            x = complex(b, one(b))
                            y = complex(n, Int64(768))
                            r = adaptMul(x, y, args...)
                            checkBigMatches(real(r), 4, 8) && 
                            checkBigMatches(imag(r), 2560, 8) &&
                            isequal(r, adaptMul(y, x, args...))
                        end
                    end
                end
            end

            @testset "The flag only controls NaN normalization" for flag in (false, true)
                @test_throws OverflowError adaptAdd(typemax(Int16), UInt8(1), flag)
                @test_throws OverflowError adaptMul(Complex{Int8}(16, 1), 
                                                    Complex{Int8}(8, 1), flag)
                @test_throws OverflowError adaptMul(Complex{Int8}(127, 1), 
                                                    Complex{Int8}(1, -1), flag)
                @test_throws OverflowError adaptMul(Complex{Int8}(127, 1), 
                                                    Complex{Int8}(1, 1), flag)
                @test adaptAdd(0xff, 0x01, flag) === 0x00 && 
                      adaptMul(0xff, 0xff, flag) === 0x01
            end
        end
    end

    @testset "`condNeg` and `checkNeg`" begin
        function conditional(x)
            y = condNeg(x, true)
            ref = adaptNeg(x)
            condNeg(x, false) === x && typeof(y) === typeof(ref) && isequal(y, ref)
        end
        matches(x, y, expected) = checkNeg(x, y) === expected && checkNeg(y, x) === expected

        @testset "Signed boundaries for $T" for T in (Int8, Int16, Int32, Int64, Int128)
            lo, hi, u = typemin(T), typemax(T), one(T)
            z = complex(u, lo)
            @test condNeg(lo, false) === lo && condNeg(z, false) === z
            @test_throws OverflowError condNeg(lo, true)
            @test_throws OverflowError condNeg(z, true)
            @test conditional(hi) && conditional(complex(-hi, u)) &&
                adaptConj(complex(lo, u)) === complex(lo, -u)
            @test matches(lo, lo, false) && matches(lo, unsigned(lo), true)
            @test matches(hi, -hi, true) && matches(lo, -big(lo), true)
        end

        @testset "Unsigned, Boolean, and mixed components" begin
            @test all(conditional, (false, true, im, 0xff, complex(0x01, 0xff)))
            @test matches(0xff, 0x01, false) && matches(false, false, true)
            @test matches(Int8(-1), 0x01, true) && matches(-1, true, true)
            z = Complex{Union{Bool, Int8}}(true, Int8(-3))
            w = Complex{Union{Int8, Int16}}(Int8(1), Int16(2))
            @test conditional(z) && conditional(w) && matches(z, complex(-1, 3), true)
            @test matches(2, complex(-2, -0.0), true) && matches(2, complex(-2, 1), false)
        end

        @testset "Floating point" begin
            for T in (Float16, Float32, Float64, BigFloat)
                a, b, c = zero(T), T(Inf), T(NaN)
                @test all(conditional, (a, -a, b, -b, c, complex(-a, b), complex(c, a)))
                @test matches(a, -a, true) && matches(b, -b, true) && matches(c, c, false)
            end
            @test matches(2^24 + 1, -Float32(2^24), false)
            x, y = setprecision(BigFloat, 128) do
                x = one(BigFloat) + BigFloat(2)^(-100)
                x, -x
            end
            setprecision(BigFloat, 16) do
                @test matches(x, y, true) && matches(x, -1, false)
            end
        end

        @testset "Rationals" begin
            @test matches(1//3, -1/3, false) && matches(1//2, -0.5, true) &&
                matches(typemin(Int64)//Int64(1), 2.0^63, true)
            @test matches(1//0, -Inf, true) && matches(0//1, -0.0, true)
            @test matches(typemin(Int8) // Int8(3), 0x80 // 0x03, true)
            @test matches(complex(1//2, -2//1), complex(-0.5, 2.0), true)
            @test matches(1//1, -1, true) && matches(1//2, -1, false)
        end

        @testset "Boolean rationals" begin
            q0 = Rational(false)
            q1 = Rational(true)

            for T in (Float16, Float32, Float64, BigFloat)
                @test checkNeg(T(0), q0) && checkNeg(q0, T(0))
                @test checkNeg(-T(1), q1) && checkNeg(q1, -T(1))
                @test !checkNeg(T(1), q1) && !checkNeg(q1, T(1))
                @test !checkNeg(T(NaN), q0) && !checkNeg(q1, T(NaN))
            end
        end

        @testset "BigFloat mixed-precision comparisons" begin
            x = BigFloat(1025; precision=64)

            setprecision(BigFloat, 8) do
                @test checkNeg(x, -1025//1) && checkNeg(-1025//1, x)
                @test !checkNeg(x, -1024//1) && !checkNeg(-1024//1, x)
                @test !checkNeg(BigFloat(NaN), 0//1)
                @test checkNeg(BigFloat(-0.0), 0//1)
                @test checkNeg(BigFloat(Inf), -1//0)
            end
        end
    end

    @testset "Mixed-precision checking" begin
        function checkPair(x, y, eq, neg)
            for (a, b) in ((x, y), (y, x))
                @test checkEqual(a, b) === eq
                @test checkNeg(a, b) === neg
                @test checkConj(a, b) === eq
                @test checkConj(complex(zero(a), a), complex(zero(b), b)) === neg
            end
        end

        @test !get_zero_subnormals()
        @test rounding(BigFloat) == RoundNearest
        @testset "Special values" begin
            for (T, k) in ((Float16,24), (Float32,149), (Float64,1074))
                t = nextfloat(zero(T))
                checkPair(t, big(1)//(big(1)<<k), true, false)
                checkPair(t, zero(T), false, false)
                checkPair(-zero(T), zero(T), true, true)
                checkPair(T(NaN), T(NaN), false, false)
                checkPair(T(NaN), big(1)//big(0), false, false)
                checkPair(T(Inf), big(1)//big(0), true, false)
                checkPair(-T(Inf), 1//0, false, true)
                checkPair(T(Inf), Rational{Bool}(true,false), true, false)
                @test !checkConj(0, complex(zero(T), t))
                @test !checkNeg(complex(zero(T), t), 0)
            end
            @test checkConj(complex(Inf,Inf), complex(Inf,-Inf))
            @test !checkConj(complex(1,NaN),complex(1,NaN))
            @test !checkNeg(complex(NaN,1),complex(NaN,-1))
        end
        @testset "Integer and rational boundaries" begin
            for T in (Int8, Int16, Int32, Int64, Int128)
                lo = typemin(T)
                checkPair(lo, lo, true, false)
                checkPair(lo, unsigned(lo), false, true)
                checkPair(lo, -big(lo), false, true)
                checkPair(lo//T(3), unsigned(lo)//unsigned(T(3)), false, true)
            end
            checkPair(0xff, 0x01, false, false)
            checkPair(false, 0x00, true, true)
            checkPair(true, -1, false, true)
            @test !checkConj(complex(0x00,0xff),complex(0x00,0x01))
        end
        @testset "Stored and working precision" begin
            x = BigFloat(1025; precision=64)
            y = BigFloat(512.5; precision=64)
            tiny = ldexp(BigFloat(1), -127)
            q = UInt128(1)//(UInt128(1)<<127)
            for p in (8, 256)
                setprecision(BigFloat, p) do
                    checkPair(x, 1024//1, false, false)
                    checkPair(x, 1025//1, true, false)
                    checkPair(x, big(-1025)//big(1), false, true)
                    checkPair(y, 1025//2, true, false)
                    checkPair(y, -1025//2, false, true)
                    checkPair(tiny, q, true, false)
                    @test checkConj(complex(x,y), complex(1025//1,-1025//2))
                    @test precision(BigFloat) == p
                end
            end
        end
        #> This stress test intentionally changes MPFR's internal exponent limit:
        #>> all MPFR operands remain in range and only the intermediate `x*2` can overflow
        @testset "Restricted MPFR exponent range" begin
            M = Base.MPFR
            old = M.get_emax()
            x = BigFloat(512.5; precision=64)
            minus_x = -x
            q = (big(1)<<100)//big(1)
            try
                for e in (101, 100, 11, 10)
                    M.set_emax!(e)
                    @test isinf(ldexp(x,1)) == (e == 10)
                    for p in (8,256)
                        setprecision(BigFloat,p) do
                            checkPair(Inf, q, false, false)
                            checkPair(-Inf, q, false, false)
                            checkPair(x, 1025//2, true, false)
                            checkPair(x, 1027//2, false, false)
                            checkPair(x, -1025//2, false, true)
                            checkPair(minus_x, -1025//2, true, false)
                            @test checkConj(complex(x,x), complex(1025//2,-1025//2))
                        end
                    end
                end
            finally
                M.set_emax!(old)
            end
            @test M.get_emax() == old
        end
    end

    @testset "Heap-allocation-free check" begin
        #> `@allocated` is evaluated twice, so that the first one absorbs the compilation
        #> For the second evaluation, each adaptive operation should be allocation free
        for x in (3, 1.5, 1//2, Complex(1, 2), 1.0 + 2.0im, Complex(1//2, -1//3))
            for f in (adaptAdd, adaptMul, checkNeg, checkConj)
                @allocated f(x, x)
                @test (@allocated f(x, x)) == 0
            end
            for f in (adaptConj, adaptNeg)
                @allocated f(x)
                @test (@allocated f(x)) == 0
            end
        end
    end

    @testset "neumaierStep" begin
        #> Check dispatch without risking a recursive call on older versions.
        @test !applicable(neumaierStep, 1.0, 2f0)
        @test !applicable(neumaierStep, 1f0, 2.0)
        z = complex(1e16, 2.0)
        @test neumaierStep(1.0, z) == neumaierStep(z, 1.0) == (z, complex(1.0))
        @test neumaierStep(1e16, 1.0) == (1e16, 1.0)
        @test neumaierStep(1.0, 1e16) == (1e16, 1.0)
        @test neumaierStep(ComplexF64(1e16, 1.0), ComplexF64(1.0, 1e16)) == 
              (ComplexF64(1e16, 1e16), ComplexF64(1.0, 1.0))
    end

    @testset "neumaierAdd" begin
        #> Residue-step methods: the float path collects the addition residue
        @test neumaierAdd(1e16, 1.0, 0.0) == neumaierAdd(1e16, 1.0) == (1e16, 1.0)
        @test neumaierAdd(1e16, -1e16, 1.0) == (0.0, 1.0)
        #> Exact fallback: (overflow-checked) plain addition with an untouched residue slot
        @test neumaierAdd(1//2, 1//3, 0//1) == neumaierAdd(1//2, 1//3) == (5//6, 0//1)
        @test neumaierAdd(Complex(1, 2), Complex(3, 4), Complex(0, 0)) == 
                         (Complex(4, 6), Complex(0, 0))
        @test_throws OverflowError neumaierAdd(typemax(Int), 1)
        @test_throws OverflowError neumaierAdd(Complex(typemax(Int), 0), Complex(1, 0))
        @test neumaierAdd(big(typemax(Int)), big(1)) == (big(typemax(Int)) + 1, big(0))
    end

    @testset "absorbResidue" begin
        #> Ignore a zero or non-finite residue. Preserve the sign of a zero sum
        @test absorbResidue(0.0, 1.0) === 1.0
        @test absorbResidue(1.0, 2.0^-52) === 1.0 + 2.0^-52
        @test absorbResidue(-0.0, 0.0) === -0.0 && absorbResidue(0.0, -0.0) === 0.0
        @test absorbResidue(Inf, -Inf) === Inf && absorbResidue(-Inf, NaN) === -Inf
        @test isnan(absorbResidue(NaN, 1.0)) && isnan(absorbResidue(NaN, NaN))
        @test absorbResidue(ComplexF64(Inf, -0.0), ComplexF64(-Inf, 0.0)) === 
              ComplexF64(Inf, -0.0)
        @test absorbResidue(ComplexF64(0.0, Inf), ComplexF64(1.0, NaN)) === 
              ComplexF64(1.0, Inf)
        #> Exact fallback: the residue slot of any other type stays zero
        @test absorbResidue(5//6, 0//1) === 5//6 && absorbResidue(3, 0) === 3
        @test absorbResidue(Complex(4, 6), Complex(0, 0)) === Complex(4, 6)
    end

    @testset "neumaierSum" begin
        @test neumaierSum([1e16, 1.0, -1e16]) == 1.0
        @test neumaierSum([1e16, 1.0, -1e16, -1.0]) == 0.0
        @test neumaierSum(ComplexF64[1e16+im, 1.0+im, -1e16-2im]) == ComplexF64(1.0, 0.0)
        @test neumaierSum(Float64[]) == 0.0
        #> A sum that is not finite is the one that plain additions give, instead of a 
        #> `NaN` made by a residue that is not finite either
        @test neumaierSum([1e308, 1e308]) === 1e308 + 1e308 === Inf
        @test neumaierSum([Inf, 1.0]) === Inf && neumaierSum([1.0, -Inf, 2.0]) === -Inf
        @test isnan(neumaierSum([Inf, -Inf])) && isnan(neumaierSum([1.0, NaN]))
        @test neumaierSum(ComplexF64[1e308 + 1.0im, 1e308 + 1e16im, -1e16im]) === 
              ComplexF64(Inf, 1.0)
        @test_throws ArgumentError neumaierSum(AbstractFloat[1.0, 2.0])
        @test neumaierSum(Union{Float64, ComplexF64}[1.0, 2.0im]) == 1.0 + 2.0im
        mixed = Union{Float64, ComplexF32}[16777217.0, -16777216.0]
        @test_throws ArgumentError neumaierSum(mixed)
        @test neumaierSum(ComplexF64, mixed) == complex(1.0)

        @test_throws ArgumentError neumaierSum(Bool[])
        @test_throws ArgumentError neumaierSum([complex(true, true)])
        q = Rational(true)
        @test_throws ArgumentError neumaierSum([q, q])
        @test_throws ArgumentError neumaierSum([complex(q, q)])
        @test_throws ArgumentError neumaierSum(Bool, [2])

        vals = [BigFloat(1025; precision=64), BigFloat(-1024; precision=64)]
        setprecision(BigFloat, 8) do
            @test neumaierSum(vals) == neumaierSum(complex.(vals)) == 1
            @test neumaierSum(i -> vals[i], BigFloat, eachindex(vals)) == 1
        end

        @test neumaierSum(Float64, Iterators.filter(>(1), [0.5, 1.5])) == 1.5
        @test neumaierSum(Float64, skipmissing([1e16, missing, 1.0, -1e16])) == 1.0
        @test neumaierSum(abs, Float64, [-1.0, 2.0]) == 3.0
        @test_throws OverflowError neumaierSum([typemax(Int), 1])
        @test neumaierSum(Int128, [typemax(Int), 1]) == Int128(typemax(Int)) + 1
        @test_throws ArgumentError neumaierSum(Complex, ComplexF64[1.0im])
        @test_throws ArgumentError let scope = (x for x in Iterators.countfrom(1.0))
            neumaierSum(Float64, scope)
        end
    end

    @testset "evalMagnitude" begin
        #> Exact cases, including the real and imaginary axes (where it equals `abs`)
        @test evalMagnitude(ComplexF64(3, 4)) == evalMagnitude(ComplexF64(-4, 3)) == 5
        @test evalMagnitude(ComplexF64(-2.0, 0)) == evalMagnitude(ComplexF64(0, -2.0)) == 2
        @test evalMagnitude(ComplexF64(0, 0)) == 0.0
        @test evalMagnitude(Complex{AbstractFloat}(3f0, 4.0)) == 5.0
        @test evalMagnitude(Complex{Real}(3, 4.0)) == 5.0

        #> A cutoff rounded up to a subnormal component must not hide its contribution.
        for (T, nx, ny) in ((Float16, 2016, 45), (Float32, 16777215, 4096),
                            (Float64, 9007199254740991, 94906266))
            u = nextfloat(zero(T))
            x, y = T(nx)*u, T(ny)*u
            @test y == x * sqrt(eps(T)/2)
            @test evalMagnitude(complex(x, prevfloat(y))) == x
            @test evalMagnitude(complex(x, y)) == nextfloat(x)
        end

        #> Each exact magnitude lies strictly between x and x + 1/2, with eps(x) == 1.
        #> Allow either neighbor here. Correct rounding would require x in all three cases.
        for z in (ComplexF16(1903, 43.625), ComplexF32(3001^2, 3001),
                  ComplexF64(67_108_865.0^2, 67_108_865))
            x = real(z)
            @test x <= evalMagnitude(z) <= nextfloat(x)
            #> More rigorous requirement: `@test evalMagnitude(z) == x`
        end

        setprecision(BigFloat, 8) do
            y = BigFloat(20; precision=64)
            for n in (257, -257)
                x = BigFloat(n; precision=64)
                z = complex(x, y)
                @test evalMagnitude(x) == evalMagnitude(complex(x)) == 256
                @test precision(evalMagnitude(x)) == 8
                @test evalMagnitude(z) == evalMagnitude(complex(y, x)) == 258
                @test precision(evalMagnitude(z)) == 8
                h = PauliSum([pauli"X"], [z])
                @test countStrings(curtail(h, 256)) == 1
            end
            z = complex(BigFloat(Inf), BigFloat(NaN))
            @test evalMagnitude(z) == Inf
            @test_throws DomainError evalMagnitude(z, false)
            @test_throws DomainError evalMagnitude(BigFloat(NaN), false)
        end

        #> `Inf` and `NaN` handling
        @test evalMagnitude(ComplexF64(Inf, NaN)) == Inf
        @test evalMagnitude(ComplexF64(-Inf,  1)) == Inf
        @test isnan(evalMagnitude(ComplexF64(NaN, 1)))
        @test isnan(evalMagnitude(ComplexF64(1, NaN)))
        @test_throws DomainError evalMagnitude(complex(Inf, NaN), false)
        @test_throws DomainError evalMagnitude(complex(NaN, 1.0), false)

        #> No spurious overflow or underflow of the squared components
        @test evalMagnitude(ComplexF64(1e300, 1e300)) == 1e300 * sqrt(2.0)
        @test evalMagnitude(ComplexF64(1e-300, 1e-300)) == Float64(sqrt(big(2.0)) * 1e-300)

        #> Generic values: within a few ulps of `abs` (`hypot`), whose last bit is 
        #> hardware-dependent, whereas `evalMagnitude` is reproducible everywhere
        for c in (0.23665594309283294 + 0.03906366194959983im, 
                  0.006570505490472972 - 0.01410983396709257im, 1.0 - 1.0im, 1f0 + 2f0im)
            @test abs(evalMagnitude(c) - abs(c)) <= 2eps(abs(c))
        end

        #> Exact coefficient types are converted to floating-point numbers first
        @test evalMagnitude(Complex(3//1, 4//1)) === evalMagnitude(Complex(3, 4)) === 5.0

        #> Data types besides `ComplexF64`
        @test evalMagnitude(ComplexF16(200, 150)) == Float16(250)
        @test evalMagnitude(ComplexF32(3, 4)) == 5f0
        @test evalMagnitude(3) == 3.0
        @test evalMagnitude(-3.0f0) == 3.0f0
    end

    @testset "extendType" begin
        @test_throws ArgumentError extendType(AbstractFloat, Float32)
        @test_throws ArgumentError extendType(Int, Signed)
        @test_throws ArgumentError extendType(Float64, Complex{AbstractFloat})
        #> Same category (both floating-point or both exact): promoted; otherwise, `T`
        @test extendType(Float32, Float64) === extendType(Float64, Float32) === Float64
        @test extendType(Int16, Rational{Int8}) === Rational{Int16}
        @test extendType(Int, Float64) === Float64
        @test extendType(Float64, Rational{Int16}) === Rational{Int16}
        #> A complex `T` has its real and imaginary parts extended alike
        @test extendType(Int16, Complex{Rational{Int8}}) === Complex{Rational{Int16}}
        @test extendType(Float64, Complex{Int}) === Complex{Int}
        @test extendType(Float64, ComplexF64) === ComplexF64

        #> The returned type sets the element type of accumulation buffers (e.g., in the 
        #> constructors of `PauliSum` and in `mul`), so every method must be inferable
        @test (@inferred extendType(Int, Float64)) === Float64
        @test (@inferred extendType(Float64, ComplexF64)) === ComplexF64
        @test (@inferred extendType(Float32, Complex{BigFloat})) === Complex{BigFloat}
    end

    @testset "toBitIntData" begin
        @test toBitIntData(UInt8(3)) === 3
        @test toBitIntData(true) === 1
        @test toBitIntData(Int8, 3) === Int8(3)
        @test toBitIntData(UInt(1):UInt(3)) === 1:3
        @test toBitIntData(Int8, 5:4) === Int8(5):Int8(4) #> Empty range
        @test_throws DomainError toBitIntData(Int8, 128)
        @test_throws DomainError toBitIntData(typemax(UInt))
        @test_throws DomainError toBitIntData(big(2)^70)
        @test_throws DomainError toBitIntData(Int8, 1:200)

        #> The error message refers to the unrepresentable value by the provided names
        @test_throws "`val`" toBitIntData(Int8, 128)
        @test_throws "`nSite`" toBitIntData(Int8, 128, :nSite)
        @test_throws "`first(posPair)`" toBitIntData(Int8, 128, :posPair, :first)
        @test_throws "`nSite`" toBitIntData(typemax(UInt), :nSite)
        @test_throws "`last(posPair)`" toBitIntData(typemax(UInt), :posPair, :last)
        @test_throws "`first(rng)`" toBitIntData(Int8, 200:300)
        @test_throws "`last(rng)`" toBitIntData(Int8, 1:200)
        @test_throws "`first(srcRange)`" toBitIntData(Int8, 200:300, :srcRange)
        @test_throws "`last(srcRange)`" toBitIntData(UInt(1):typemax(UInt), :srcRange)

        #> `@allocated` is evaluated twice, so that the first one absorbs the compilation. 
        #> For the second evaluation, converting a representable range should be 
        #> allocation free (i.e., no part of the error message is prepared in advance).
        for rng in (2:5, UInt(2):UInt(5))
            @allocated toBitIntData(rng, :srcRange)
            @test (@allocated toBitIntData(rng, :srcRange)) == 0
        end
    end
end
