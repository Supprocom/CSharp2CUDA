using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using Supprocom.CSharp2CUDA.Runtime;
using Supprocom.CSharp2CUDA.Runtime.CacheProbe;

const int KeyCount = 3;

if (args.Length == 1 && string.Equals(args[0], "trap", StringComparison.Ordinal))
    return TrapProbe.Run();

if (args.Length == 2 && string.Equals(args[0], "transpile", StringComparison.Ordinal))
    return TranspileProbe.Run(args[1]);

if (args.Length != 6)
{
    Console.Error.WriteLine(
        "usage: CacheProbe transpile <cacheDirectory> | CacheProbe trap | CacheProbe <cacheDirectory> <keySeed> <payloadSize> <counterFile> <maxBytes> <iterations>");
    return 2;
}

var directory = args[0];
var seed = args[1];
var payloadSize = int.Parse(args[2], CultureInfo.InvariantCulture);
var counterFile = args[3];
var maxBytes = long.Parse(args[4], CultureInfo.InvariantCulture);
var iterations = int.Parse(args[5], CultureInfo.InvariantCulture);

var store = new CudaCacheStore(new CudaCacheOptions
{
    Directory = directory,
    MaxBytes = maxBytes,
    MaxMemoryBytes = 0,
});

for (var iteration = 0; iteration < iterations; iteration++)
{
    for (var index = 0; index < KeyCount; index++)
    {
        var key = new CudaCacheKeyBuilder("csharp2cuda-cache-probe")
            .Add("seed", seed)
            .Add("index", index)
            .Build();
        var bytes = store.GetOrAdd(key, "probe", () => Produce(key.ToString(), seed, index, payloadSize, counterFile));
        Console.Out.WriteLine(
            string.Create(
                CultureInfo.InvariantCulture,
                $"{index} {Convert.ToHexStringLower(SHA256.HashData(bytes))}"));
    }
}
return 0;

static byte[] Produce(string keyHex, string seed, int index, int payloadSize, string counterFile)
{
    using (var counter = new FileStream(counterFile, FileMode.Append, FileAccess.Write, FileShare.ReadWrite))
    {
        counter.Write(Encoding.UTF8.GetBytes(keyHex + "\n"));
    }
    var payload = new byte[payloadSize];
    var offset = 0;
    var block = 0;
    while (offset < payload.Length)
    {
        var hash = SHA256.HashData(Encoding.UTF8.GetBytes(string.Create(CultureInfo.InvariantCulture, $"{seed}/{index}/{block++}")));
        var count = Math.Min(hash.Length, payload.Length - offset);
        hash.AsSpan(0, count).CopyTo(payload.AsSpan(offset));
        offset += count;
    }
    return payload;
}
