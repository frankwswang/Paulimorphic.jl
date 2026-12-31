using Test
using Paulimorphic: MemoryChain, genMemory, updateNeuAccumulator!, NeuAccumulator

if !isdefined(@__MODULE__, :withExponentRange)
    include("../shared-functions/ExponentRange.jl")
end

@testset "Query.jl" begin
    @testset "Rational conversion with restricted exponents" begin
        withExponentRange(emax=8) do
            setprecision(BigFloat, 8) do
                for mode in (RoundNearest, RoundUp, RoundDown, RoundToZero,
                             RoundFromZero)
                    setrounding(BigFloat, mode) do
                        up = mode in (RoundUp, RoundFromZero)
                        down = mode in (RoundDown, RoundFromZero)
                        #> Test a midpoint, a value just below it and a large numerator
                        n = big(1) << 300
                        for q in (257//256, big(258)//257, n//(n+1))
                            a = only(genMemory(BigFloat, q))
                            b = only(genMemory(BigFloat, -q))
                            if q > 1
                                @test a == (up ? nextfloat(one(a)) : one(a))
                                @test b == (down ? -nextfloat(one(a)) : -one(a))
                            else
                                @test a == (mode in (RoundDown, RoundToZero) ?
                                            prevfloat(one(a)) : one(a))
                            end
                        end
                    end
                end
            end
        end
        withExponentRange(emax=0) do
            @test only(genMemory(BigFloat, 1//0)) == Inf
            @test only(genMemory(BigFloat, -1//0)) == -Inf
        end
    end

    @testset "MemoryChain" begin
        m1 = genMemory([1, 2, 3])
        m2 = genMemory([4.0, 5.0])
        chain = MemoryChain(m1, m2)
        @test chain isa AbstractVector{Float64}
        @test length(chain) == 5
        @test chain[1] === 1.0 && chain[3] === 3.0 && chain[4] === 4.0 && chain[end] === 5.0
        @test_throws BoundsError chain[0]
        @test_throws BoundsError chain[6]
        #> Iteration must visit every element exactly once, including the last one
        @test collect(chain) == [1.0, 2.0, 3.0, 4.0, 5.0]
        @test [x for x in chain] == [1.0, 2.0, 3.0, 4.0, 5.0]
        @test sum(chain) == 15.0
        @test maximum(chain) == 5.0 && 5.0 in chain
        #> Writing through the chain modifies the underlying segment
        chain[4] = 9.0
        @test m2[1] == 9.0
        #> Explicit element type and conversions
        @test collect(MemoryChain{Int}(m1)) == [1, 2, 3]
        setprecision(BigFloat, 8) do
            q = genMemory([big(258)//257])
            @test MemoryChain{BigFloat}(q)[1] == 1
            dst = genMemory([BigFloat(0)])
            chainBig = MemoryChain(dst)
            chainBig[1] = only(q)
            @test only(dst) == 1
            @test only(genMemory(BigFloat, q)) == only(genMemory(BigFloat, only(q))) == 1
        end
        z = Complex{Real}(Int64(2)^53 + 1, 0.5)
        mixed = MemoryChain{Complex{Real}}(genMemory([z]), genMemory([1]))
        @test mixed[1] isa eltype(mixed) && reim(mixed[1]) === reim(z)
        @test mixed[2] isa eltype(mixed) && mixed[2] == 1
        @test_throws ArgumentError MemoryChain{Int}(genMemory(["a"]))
        @test_throws InexactError MemoryChain{Int}(genMemory([0.5]))[1]
        #> Empty chains
        @test isempty(MemoryChain{Int}()) && collect(MemoryChain{Int}()) == Int[]
        @test_throws BoundsError MemoryChain{Int}()[1]
    end

    @testset "genMemory" begin
        @test genMemory([1 2; 3 4]) == Memory{Int}([1, 3, 2, 4])
        @test genMemory(Float64, [1, 2]) isa Memory{Float64}
        @test genMemory(3) isa Memory{Int} && genMemory(3)[] == 3
    end

    @testset "updateNeuAccumulator!" begin
        acc = NeuAccumulator{Symbol, Float64}()
        @test updateNeuAccumulator!(acc, :a=>1e16)
        @test !updateNeuAccumulator!(acc, :a=>1.0)
        @test !updateNeuAccumulator!(acc, :a=>-1e16)
        @test sum(acc[:a]) == 1.0 #> Naive accumulation would give 0.0
    end
end
