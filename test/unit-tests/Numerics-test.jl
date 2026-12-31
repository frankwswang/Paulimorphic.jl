using Test
using Paulimorphic: @pauli_str, PauliSum, countStrings, curtail
using Paulimorphic: neumaierStep, neumaierAdd, neumaierSum, evalMagnitude, extendType
using Paulimorphic: adaptAdd, adaptMul, adaptConj, adaptNeg, condNeg, toBitIntData
using Paulimorphic: checkEqual, checkNeg, checkConj, finishNeumaierSum, evalHypotenuse
using Paulimorphic: accurateApply, genComplex, isSumZero, prepareOperand

if !isdefined(@__MODULE__, :withExponentRange)
    include("../shared-functions/ExponentRange.jl")
end

@testset "Numerics.jl" begin
    @testset "prepareOperand" begin
        setprecision(BigFloat, 8) do
            @test (@inferred prepareOperand(BigFloat, 257)) isa BigInt
            z = @inferred prepareOperand(Complex{BigFloat}, complex(257, -257))
            @test z isa Complex{BigInt} && z == complex(257, -257)
            @test prepareOperand(BigFloat, 257.0) == 257
            @test prepareOperand(BigFloat, 258//257) == 1
            @test prepareOperand(BigFloat, BigFloat(1025; precision=64)) == 1025
            @test prepareOperand(Complex{BigFloat}, 257.0f0) == complex(257, 0)
            @test_throws InexactError prepareOperand(BigFloat, complex(257.0, 1.0))
            @test prepareOperand(ComplexF64, 3) === ComplexF64(3)
        end

        @testset "MPFR input range" begin
            large = BigFloat(256)
            small = BigFloat(2.0^-10)
            withExponentRange(emin=-8, emax=8) do
                for F in (Float16, Float32, Float64)
                    for x in (F(2.0^-9), F(-255), F(-0.0), F(Inf), F(NaN))
                        @test isequal(prepareOperand(BigFloat, x), x)
                    end
                    @test_throws DomainError prepareOperand(BigFloat, F(256))
                    z = complex(F(1), F(-2.0^-10))
                    @test_throws DomainError prepareOperand(Complex{BigFloat}, z)
                end
                @test_throws DomainError prepareOperand(BigFloat, large)
                @test_throws DomainError prepareOperand(BigFloat, small)
                @test prepareOperand(BigFloat, 257) isa BigInt
                @test prepareOperand(BigFloat, 257//256) == 257 / 256
                @test_throws DomainError prepareOperand(BigFloat, prevfloat(2.0^-9))
                for p in (8, 256)
                    setprecision(BigFloat, p) do
                        @test prepareOperand(BigFloat, prevfloat(256.0)) == prevfloat(256.0)
                        @test_throws DomainError prepareOperand(BigFloat, 256.0)
                    end
                end
            end
            @test prepareOperand(BigFloat, large) === large
        end
    end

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

        @testset "Working precision and NaN handling" begin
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

                    #> Preserve the integer product until the real subtraction
                    setprecision(BigFloat, 8) do
                        x, w = BigFloat(256), complex(1, 1)
                        for T in (Int64, UInt64, Int128, UInt128)
                            y = T(257)
                            a, b = Complex{Real}(x, y), Complex{Real}(y, x)
                            @test adaptMul(a, w) == complex(-1, 512)
                            @test adaptMul(b, w) == complex(1, 512)
                        end
                    end

                    #> Distinguish exact cancellation from subtraction of integer zero
                    w = Complex{Int32}(1, 1)
                    for T in (Int32, BigInt)
                        a = Complex{Real}(T(-1), BigFloat(-1))
                        @test isequal(real(adaptMul(a, w)), zero(BigFloat))
                        b = Complex{Real}(T(0), zero(BigFloat))
                        @test isequal(real(adaptMul(b, w)), -zero(BigFloat))
                        setrounding(BigFloat, RoundDown) do
                            c = Complex{Real}(zero(BigFloat), T(0))
                            @test isequal(real(adaptMul(c, w)), zero(BigFloat))
                            @test isequal(real(adaptMul(a, w)), -zero(BigFloat))
                        end
                    end

                    #> At 8 bits, rounding 257 to 256 before arithmetic loses the low bit.
                    #> Scale by a power of two to exceed `typemax(UInt128)`.
                    setprecision(BigFloat, 8) do
                        scale = BigInt(1) << 128
                        n, x, y = 257scale, BigFloat(256scale), BigFloat(3)
                        @test checkBigMatches(accurateApply(+, -x, n), scale, 8)
                        @test checkBigMatches(accurateApply(+, n, -x), scale, 8)
                        @test checkBigMatches(accurateApply(-, x, n), -scale, 8)
                        @test checkBigMatches(accurateApply(-, n, x), scale, 8)
                        @test checkBigMatches(accurateApply(*, y, n), 772scale, 8)
                        @test checkBigMatches(accurateApply(*, n, y), 772scale, 8)
                    end

                    for p in (8, 256)
                        setprecision(BigFloat, p) do
                            n = BigFloat(-NaN; precision=128)
                            x = BigFloat(1025; precision=128)
                            z = BigFloat(-0.0; precision=128)
                            expected = p == 8 ? 1024 : 1025
                            for y in (false, Int64(0), Int128(0), BigInt(0))
                                @test checkBigMatches(accurateApply(+, z, y), -0.0, p)
                                @test checkBigMatches(accurateApply(+, y, z), -0.0, p)
                                @test checkBigMatches(accurateApply(+, x, y), expected, p)
                                @test checkBigMatches(accurateApply(-, z, y), -0.0, p)
                                @test checkBigMatches(accurateApply(-, y, z), 0.0, p)
                                @test checkBigMatches(accurateApply(-, x, y), expected, p)
                                @test checkBigMatches(accurateApply(-, y, x), -expected, p)
                            end
                            @test checkBigMatches(accurateApply(*, x, true), expected, p)
                            @test checkBigMatches(accurateApply(*, true, x), expected, p)
                            @test checkBigMatches(accurateApply(*, n, false), -0.0, p)
                            inf = BigFloat(-Inf; precision=128)
                            @test checkBigMatches(accurateApply(*, false, inf), -0.0, p)
                            @test isnan(accurateApply(*, Int8(0), inf))
                            @test isnan(accurateApply(*, BigInt(0), inf))
                            @test isnan(accurateApply(*, inf, BigInt(0)))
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

    @testset "Promotion of rational components to BigFloat" begin
        setprecision(BigFloat, 8) do
            for q in (258//257, big(258)//257)
                @test iszero(adaptAdd(BigFloat(-1), q))
                @test iszero(adaptAdd(q, BigFloat(-1)))
                @test adaptAdd(BigFloat(-1), complex(q, q)) == complex(0, 1)
                a = Complex{Real}(BigFloat(1), q)
                b = Complex{Real}(1, 1)
                @test adaptMul(a, b) == complex(0, 2)
                @test adaptMul(Complex{Real}(q, BigFloat(1)), b) == complex(0, 2)
            end
            @test adaptMul(1.0, big(258)//257) == 1
            @test iszero(adaptAdd(big(258)//257, -1.0))

            #> The order of the operands matters for subtraction
            q = 258//257
            @test accurateApply(-, q, BigFloat(2)) == -1
            @test accurateApply(-, BigFloat(2), q) == 1

            #> An unmodified component of a heterogeneous input keeps its original type
            z = adaptAdd(BigFloat(-1), Complex{Real}(q, q))
            @test iszero(real(z)) && imag(z) === q

            #> Mixed floating-point arithmetic uses the unrounded Float64 operand
            @test adaptAdd(BigFloat(-256), 257.0) == 1
            @test adaptMul(257.0, BigFloat(3)) == 772
        end
    end

    @testset "Arithmetic and complex construction" begin
        @test genComplex(Val(true), Int16(2), 3.0) === ComplexF64(2, 3)
        setprecision(BigFloat, 8) do
            x = BigFloat(1025; precision=64)
            n = Int64(257)
            @test !applicable(accurateApply, Complex, x, n)
            @test accurateApply(+, BigFloat(-256), n) == 1
            @test accurateApply(*, n, BigFloat(3)) == 772

            #> Promotion rounds the integer component and preserves the stored float
            z = genComplex(Val(true), x, n)
            @test z isa Complex{BigFloat}
            @test real(z) == 1025 && precision(real(z)) == 64
            @test imag(z) == 256 && precision(imag(z)) == 8
            w = genComplex(Val(false), x, n)
            @test w isa Complex{Union{BigFloat, Int64}}
            @test real(w) == 1025 && precision(real(w)) == 64 && imag(w) === n

            #> Rounding the two integers before division would give 258/256
            for q in (258//257, big(258)//257)
                @test genComplex(Val(true), q, BigFloat(2)) == complex(1, 2)
                @test genComplex(Val(true), BigFloat(2), q) == complex(2, 1)
                @test imag(genComplex(Val(false), x, q)) === q
            end

            #> Only the real part participates in addition. The imaginary part
            #> follows the component promotion rule of the original complex input.
            @test adaptAdd(BigFloat(-256), complex(n, n)) == complex(1, 256)
            @test imag(adaptAdd(BigFloat(-256), Complex{Real}(n, n))) === n
        end
    end

    @testset "Checked negation of stored complex components" begin
        for T in (Real, Signed, Union{Int8, BigInt})
            z = Complex{T}(Int8(1), typemin(Int8))
            @test_throws OverflowError adaptNeg(z)
            @test_throws OverflowError adaptConj(z)
            @test_throws OverflowError condNeg(z, true)
            @test condNeg(z, false) === z
            w = Complex{T}(typemin(Int8), Int8(2))
            @test_throws OverflowError adaptNeg(w)
            @test adaptConj(w) == complex(typemin(Int8), Int8(-2))
        end
    end

    @testset "Stored precision under negation and conjugation" begin
        x, y = BigFloat(1025; precision=64), BigFloat(513; precision=32)
        for p in (8, 128)
            setprecision(BigFloat, p) do
                n = @inferred adaptNeg(x)
                @test n == -1025 && precision(n) == 64
                @test signbit(adaptNeg(BigFloat(0; precision=64)))
                for z in (complex(x, y), Complex{Real}(x, y))
                    @test condNeg(z, false) === z
                    a, b = condNeg(z, true), adaptConj(z)
                    @test a == complex(-1025, -513) && b == complex(1025, -513)
                    @test precision.(reim(a)) == precision.(reim(b)) == (64, 32)
                end
                @test precision(BigFloat) == p
            end
        end
    end

    @testset "Heterogeneous complex components" begin
        z = Complex{Real}(Float16(0), Int32(100_000))
        @test imag(adaptNeg(z)) == imag(adaptConj(z)) == -100_000
        @test reim(adaptAdd(z, false)) == reim(adaptMul(true, z)) == reim(z)
        @test reim(adaptAdd(complex(false), z)) == reim(z)
        w = Complex{Real}(Int8(-3), UInt8(4))
        @test reim(adaptConj(w)) == (Int8(-3), -UInt8(4))
        @test reim(adaptNeg(Complex{Integer}(Int8(3), UInt8(4)))) == reim(adaptConj(w))
        @test reim(adaptAdd(false, w)) == reim(adaptMul(w, true)) == reim(w)
        v = Complex{Union{Int8, Bool}}(Int8(3), true)
        @test adaptMul(v, complex(true, true)) == complex(2, 4)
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
        #> Restrict the MPFR exponent range while keeping the BigFloat inputs in range
        @testset "Restricted MPFR exponent range" begin
            old = exponent(floatmax(BigFloat))
            x = BigFloat(512.5; precision=64)
            minus_x = -x
            q = (big(1)<<100)//big(1)
            withExponentRange(emax=8) do
                setprecision(BigFloat, 8) do
                    for mode in (RoundNearest, RoundUp, RoundDown, RoundToZero,
                                 RoundFromZero)
                        setrounding(BigFloat, mode) do
                            #> 128 * 2 can saturate at 255, but 128 != 255/2
                            checkPair(BigFloat(128), 255//2, false, false)
                            checkPair(BigFloat(-128), -255//2, false, false)
                            checkPair(BigFloat(127.5), 255//2, true, false)

                            #> Only the intermediate integer would exceed the range
                            for T in (Int32, Int64, Int128, UInt128, BigInt)
                                a = T(257)
                                b = BigFloat(255)
                                @test adaptAdd(-b, a) == 2
                                @test accurateApply(-, a, b) == 2
                                @test accurateApply(-, b, a) == -2
                                @test adaptMul(BigFloat(0.5), T(258)) == 129
                            end
                        end
                    end
                end
                #> Extra precision cannot extend the exponent range of BigFloat
                setprecision(BigFloat, 256) do
                    @test adaptAdd(BigFloat(-255), Int128(257)) == 2
                end
            end
            for e in (101, 100, 11, 10)
                withExponentRange(emax=e) do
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
            end
            @test exponent(floatmax(BigFloat)) == old
        end
    end

    @testset "Heap-allocation-free check" begin
        #> `@allocated` is evaluated twice, so that the first one absorbs the compilation.
        #> For the second evaluation, each adaptive operation should be allocation free.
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
        #> Check dispatch without risking a recursive call on older versions
        @test !applicable(neumaierStep, 1.0, 2f0)
        @test !applicable(neumaierStep, 1f0, 2.0)
        z = complex(1e16, 2.0)
        @test neumaierStep(1.0, z) == neumaierStep(z, 1.0) == (z, complex(1.0))
        @test neumaierStep(1e16, 1.0) == (1e16, 1.0)
        @test neumaierStep(1.0, 1e16) == (1e16, 1.0)
        @test neumaierStep(ComplexF64(1e16, 1.0), ComplexF64(1.0, 1e16)) == 
              (ComplexF64(1e16, 1e16), ComplexF64(1.0, 1.0))
    end

    @testset "BigFloat operands at working precision" begin
        x = BigFloat(1025; precision=64)
        y = BigFloat(-1025; precision=32)
        z = BigFloat(-1024; precision=32)
        r = BigFloat(-257//256; precision=64)
        setprecision(BigFloat, 8) do
            #> All three inputs have magnitude 1024 after conversion
            for (a, b) in ((x, y), (y, x), (x, z), (z, x))
                total, residue = neumaierStep(a, b)
                @test (total, residue) == (0, 0)
                @test precision(total) == precision(residue) == 8
            end
            #> Only the addition of 1 to 1024 contributes to the residue
            @test neumaierStep(x, one(BigFloat)) == (1024, 1)
            @test neumaierAdd(x, one(BigFloat), r) == (1024, 0)
            @test neumaierAdd(complex(x, x), Complex{BigFloat}(1, 1),
                              complex(r, r)) == (complex(1024, 1024), 0)
            @test finishNeumaierSum(x, z) == 0
            @test finishNeumaierSum(z, x) == 0
            #> Preserve naive sum precision when the residue is zero
            @test precision(finishNeumaierSum(x, zero(BigFloat))) == 64
            @test signbit(finishNeumaierSum(BigFloat(-0.0; precision=64), zero(BigFloat)))

            #> In a mixed step the imaginary part bypasses the addition
            for args in ((z, complex(x, y)), (complex(x, y), z))
                total, residue = neumaierStep(args...)
                @test total == complex(0, -1024) && iszero(residue)
                @test precision.(reim(total)) == precision.(reim(residue)) == (8, 8)
            end
        end
        setprecision(BigFloat, 2) do
            t = BigFloat(1.875; precision=4)
            @test neumaierStep(t, t) == (4, 0) #> Both inputs round to 2
        end
        setprecision(BigFloat, 128) do
            total, residue = neumaierStep(z, complex(x, y))
            @test total == complex(1, -1025) && iszero(residue)
            @test precision.(reim(total)) == precision.(reim(residue)) == (128, 128)
        end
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

    @testset "finishNeumaierSum" begin
        #> Ignore a zero or non-finite residue: preserve the sign of a zero sum
        @test finishNeumaierSum(0.0, 1.0) === 1.0
        @test finishNeumaierSum(1.0, 2.0^-52) === 1.0 + 2.0^-52
        @test finishNeumaierSum(-0.0, 0.0) === -0.0 && finishNeumaierSum(0.0, -0.0) === 0.0
        @test finishNeumaierSum(Inf, -Inf) === Inf && finishNeumaierSum(-Inf, NaN) === -Inf
        @test isnan(finishNeumaierSum(NaN, 1.0)) && isnan(finishNeumaierSum(NaN, NaN))
        @test finishNeumaierSum(ComplexF64(Inf, -0.0), ComplexF64(-Inf, 0.0)) === 
              ComplexF64(Inf, -0.0)
        @test finishNeumaierSum(ComplexF64(0.0, Inf), ComplexF64(1.0, NaN)) === 
              ComplexF64(1.0, Inf)
        #> Exact sums pass a zero residue; direct calls can supply a nonzero one
        @test finishNeumaierSum(5//6, 0//1) === 5//6 && finishNeumaierSum(3, 0) === 3
        @test finishNeumaierSum(Complex(4, 6), Complex(0, 0)) === Complex(4, 6)
        q = complex(1//3, 2//5)
        @test finishNeumaierSum(q, zero(q)) == q
        @allocated finishNeumaierSum(q, zero(q))
        @test (@allocated finishNeumaierSum(q, zero(q))) == 0
        @test finishNeumaierSum(q, complex(0//1, 1//5)) == complex(1//3, 3//5)
        @test finishNeumaierSum(0x01//0x03, 0x00//0x01) === 0x01//0x03
        @test finishNeumaierSum(1//3, 1//6) == 1//2
        @test_throws OverflowError finishNeumaierSum(typemax(Int)//1, 1//1)
    end

    @testset "isSumZero" begin
        @test isSumZero(Float64[])
        @test isSumZero([0.0, -0.0])
        @test isSumZero([1e16, 1.0, -1e16, -1.0])
        @test !isSumZero([1e16, 1.0, -1e16])
        @test isSumZero(first, Float64, [(0.5, :a), (0.25, :b), (-0.75, :c)])
        @test !isSumZero(last, Int128, [(:a, Int128(1)), (:b, Int128(-2))])
        @test isSumZero(Rational{BigInt}[1//6, 1//3, -1//2])
        @test !isSumZero([typemin(Int), typemin(Int)])
        #> A standalone Int128 array may already use its full range.
        @test !isSumZero(fill(typemin(Int128), 2))

        #> Read only the view and leave the entire parent array unchanged.
        a = [Inf, 1.0, -0.0, -0.25, -0.75, -Inf]
        before = copy(a)
        @test isSumZero(@view a[begin+1:end-1])
        @test isequal(a, before)

        #> The endpoints are valid even when a separate scale factor would overflow.
        hi, lo = floatmax(BigFloat), floatmin(BigFloat)
        @test isSumZero([hi, lo, -hi, -lo])
        @test !isSumZero([hi, lo, -hi])

        #> The inputs fit, but their integer significands fall below the minimum.
        x = BigFloat(65536; precision=8)
        withExponentRange(emin=16) do
            @test !isSumZero([x, x, x])
        end

        #> The integer fits even though the scale factor 2^27 does not.
        x = BigFloat(2.0^-20; precision=8)
        y = BigFloat(-2.0^-19; precision=8)
        withExponentRange(emin=-32, emax=8) do
            @test isSumZero([x, x, y])
            @test !isSumZero([x, y])
        end

        #> Exercise a full word and a partial word. Only the last bit differs.
        a, b, c = setprecision(BigFloat, 8sizeof(UInt)+1) do
            (prevfloat(BigFloat(2)), nextfloat(BigFloat(1)), BigFloat(-3))
        end
        oneBig, outside = BigFloat(1), BigFloat(256)
        withExponentRange(emax=8) do
            @test isSumZero([a, b, c])
            @test !isSumZero([a, oneBig, c])
            @test_throws DomainError isSumZero([outside])
        end
    end

    @testset "neumaierSum" begin
        @test neumaierSum([1e16, 1.0, -1e16]) == 1.0
        @test neumaierSum([1e16, 1.0, -1e16, -1.0]) == 0.0
        @test neumaierSum(ComplexF64[1e16+im, 1.0+im, -1e16-2im]) == ComplexF64(1.0, 0.0)
        @test neumaierSum(Float64[]) == 0.0
        #> A sum that is not finite is the one that plain additions give, instead of a 
        #> `NaN` made by a residue that is not finite either.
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

        vals = [BigFloat(1025; precision=64), BigFloat(-1024; precision=32)]
        pairs = [complex(x, x) for x in vals]
        for (p, expected) in ((8, 0), (11, 1), (128, 1))
            setprecision(BigFloat, p) do
                @test neumaierSum(vals) == expected
                @test neumaierSum(i -> vals[i], BigFloat, eachindex(vals)) == expected
                s = neumaierSum(pairs)
                @test s == complex(expected, expected)
                @test precision.(reim(s)) == (p, p)
            end
        end
        setprecision(BigFloat, 8) do
            @test neumaierSum(BigFloat, [1024, 1, -1024]) == 1
            @test iszero(neumaierSum([first(vals), BigFloat(-1025; precision=64)]))
        end

        #> A single term keeps its stored precision, even in a filtered iterator
        for p in (8, 128)
            setprecision(BigFloat, p) do
                x, y = vals
                c = complex(x, y)
                lone = @inferred neumaierSum([x])
                @test lone == 1025 && precision(lone) == 64
                @test signbit(neumaierSum([BigFloat(-0.0; precision=64)]))
                @test precision(neumaierSum([BigFloat(NaN; precision=64)])) == 64
                @test precision.(reim(@inferred neumaierSum([c]))) == (64, 32)
                @test precision(@inferred neumaierSum(BigFloat[])) == p
                @test precision(@inferred neumaierSum([x, zero(BigFloat)])) == p
                it = Iterators.filter(>(0), Iterators.Stateful(vals))
                @test neumaierSum(BigFloat, it) == 1025
                @test isempty(it)
            end
        end

        #> 258/257 lies just below the midpoint 257/256 at eight bits
        setprecision(BigFloat, 8) do
            for q in (258//257, big(258)//257)
                @test (@inferred neumaierSum(BigFloat, [q])) == 1
                @test neumaierSum(BigFloat, [q, -one(q)]) == 0
                @test neumaierSum(BigFloat, [complex(q)]) == 1
                @test_throws InexactError neumaierSum(BigFloat, [complex(q, q)])
                @test neumaierSum(Complex{BigFloat}, [q]) == 1
                z = complex(q, -q)
                @test (@inferred neumaierSum(Complex{BigFloat}, [z])) == complex(1, -1)
                for mode in (RoundNearest, RoundDown, RoundUp, RoundToZero, RoundFromZero)
                    setrounding(BigFloat, mode) do
                        x = mode in (RoundUp, RoundFromZero) ? 129//128 : 1//1
                        y = mode in (RoundDown, RoundFromZero) ? -129//128 : -1//1
                        @test neumaierSum(identity, Complex{BigFloat}, [z]) == complex(x, y)
                    end
                end
            end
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
        @test evalMagnitude(Complex{Integer}(UInt8(4), Int8(-3))) == 5.0
        @test evalMagnitude(Complex{Real}(Float16(0), Int32(100_000))) == 100_000.0
        @test_throws ArgumentError evalMagnitude(Complex{Real}(NaN, 1), false)

        #> The real-axis shortcut must preserve the common floating-point type
        n = Int64(2)^24 + 1
        @test evalMagnitude(Complex{Real}(n, 0f0)) === Float64(n)
        @test evalMagnitude(Complex{Real}(0f0, n)) === Float64(n)
        @test evalMagnitude(Complex{Real}(-1, zero(UInt))) === 1.0

        setprecision(BigFloat, 128) do
            n = Int64(2)^53 + 1
            z = zero(BigFloat)
            for v in (n, n//2)
                @test evalMagnitude(Complex{Real}(v, z)) == v
                @test evalMagnitude(Complex{Real}(z, v)) == v
            end
        end
        setprecision(BigFloat, 8) do
            #> 258/257 lies just below the midpoint between 1 and 1 + 1/128
            q = big(258)//257
            @test evalMagnitude(q) == evalMagnitude(complex(q)) == 1
            @test evalMagnitude(Complex{Real}(258//257, zero(BigFloat))) == 1
            #> A Float64 intermediate rounds this integer to an exact midpoint
            n = Int64(2)^53 + Int64(2)^45 + 1
            @test evalMagnitude(Complex{Real}(n, zero(BigFloat))) == BigFloat(n)
        end

        #> Check the helper directly because the real-axis shortcut can bypass it
        for T in (Float16, Float32, Float64)
            @test iszero(evalHypotenuse(zero(T), zero(T)))
            u = nextfloat(zero(T))
            @test evalMagnitude(complex(-u, -zero(T))) == u
            @test evalMagnitude(complex(T(NaN), T(Inf))) == T(Inf)
            @test_throws ArgumentError evalMagnitude(complex(T(NaN), zero(T)), false)
        end

        #> A cutoff rounded up to a subnormal component must not hide its contribution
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
            #> Round the signed input first. In particular, -257 rounds up to -256
            xNeg = BigFloat(-257; precision=64)
            for (mode, expected) in ((RoundNearest, 256), (RoundToZero, 256),
                                     (RoundFromZero, 258), (RoundUp, 256), (RoundDown, 258))
                setrounding(BigFloat, mode) do
                    m = evalMagnitude(xNeg)
                    @test m == evalMagnitude(complex(xNeg)) == expected
                    @test precision(m) == 8
                    @test isequal(evalMagnitude(BigFloat(-0.0; precision=64)), 0.0)
                end
            end

            #> At 8 bits, 257 rounds to 256 before computing the hypotenuse
            @test evalMagnitude(Complex{AbstractFloat}(257.0, y)) == 256
            @test evalMagnitude(Complex{Real}(y, Int32(257))) == 256
            @test evalMagnitude(Complex{BigInt}(257, 20)) == 256
            @test evalMagnitude(Complex{Real}(257//2, BigFloat(10))) == 128
            for n in (257, -257)
                x = BigFloat(n; precision=64)
                z = complex(x, y)
                @test evalMagnitude(x) == evalMagnitude(complex(x)) == 256
                @test precision(evalMagnitude(x)) == 8
                @test hypot(x, y) == 258
                @test evalMagnitude(z) == evalMagnitude(complex(y, x)) == 256
                @test precision(evalMagnitude(z)) == 8
                h = PauliSum([pauli"X"], [z])
                @test countStrings(curtail(h, 256)) == 0
                @test countStrings(curtail(h, 256; inclusive=true)) == 1
            end
            z = complex(BigFloat(Inf), BigFloat(NaN))
            @test evalMagnitude(z) == Inf
            @test_throws ArgumentError evalMagnitude(z, false)
            @test_throws ArgumentError evalMagnitude(BigFloat(NaN), false)
        end

        #> `Inf` and `NaN` handling
        @test evalMagnitude(ComplexF64(Inf, NaN)) == Inf
        @test evalMagnitude(ComplexF64(-Inf,  1)) == Inf
        @test isnan(evalMagnitude(ComplexF64(NaN, 1)))
        @test isnan(evalMagnitude(ComplexF64(1, NaN)))
        @test_throws ArgumentError evalMagnitude(complex(Inf, NaN), false)
        @test_throws ArgumentError evalMagnitude(complex(NaN, 1.0), false)

        #> No spurious overflow or underflow of the squared components
        @test evalMagnitude(ComplexF64(1e300, 1e300)) == 1e300 * sqrt(2.0)
        @test evalMagnitude(ComplexF64(1e-300, 1e-300)) == Float64(sqrt(big(2.0)) * 1e-300)

        #> Generic values: within a few ulps of `abs` (`hypot`), whose last bit is 
        #> hardware-dependent, whereas `evalMagnitude` is reproducible everywhere.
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
