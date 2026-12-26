using System.Text;
using Supprocom.CSharp2CUDA.BclSources;

namespace Supprocom.CSharp2CUDA.MarkedMethods;

internal static class MarkedDictionaryHelpers
{
    public const uint FixedStringHashSeed = 0x9E3779B9u;
    public const int MaxPrimeArrayLength = 0x7FFFFFC3;

    private static readonly int[] Primes =
    [
        3, 7, 11, 17, 23, 29, 37, 47, 59, 71, 89, 107, 131, 163, 197, 239, 293, 353, 431, 521, 631, 761, 919,
        1103, 1327, 1597, 1931, 2333, 2801, 3371, 4049, 4861, 5839, 7013, 8419, 10103, 12143, 14591,
        17519, 21023, 25229, 30293, 36353, 43627, 52361, 62851, 75431, 90523, 108631, 130363, 156437,
        187751, 225307, 270371, 324449, 389357, 467237, 560689, 672827, 807403, 968897, 1162687, 1395263,
        1674319, 2009191, 2411033, 2893249, 3471899, 4166287, 4999559, 5999471, 7199369
    ];

    public const string HashPrimeHelpers = """
        static __device__ const int csharp2cuda_hash_primes[72] = {
            3, 7, 11, 17, 23, 29, 37, 47, 59, 71, 89, 107, 131, 163, 197, 239, 293, 353, 431, 521, 631, 761, 919,
            1103, 1327, 1597, 1931, 2333, 2801, 3371, 4049, 4861, 5839, 7013, 8419, 10103, 12143, 14591,
            17519, 21023, 25229, 30293, 36353, 43627, 52361, 62851, 75431, 90523, 108631, 130363, 156437,
            187751, 225307, 270371, 324449, 389357, 467237, 560689, 672827, 807403, 968897, 1162687, 1395263,
            1674319, 2009191, 2411033, 2893249, 3471899, 4166287, 4999559, 5999471, 7199369
        };
        static __device__ __forceinline__ bool csharp2cuda_hash_is_prime(int candidate)
        {
            if ((candidate & 1) != 0)
            {
                for (int divisor = 3; (long long)divisor * (long long)divisor <= (long long)candidate; divisor += 2)
                {
                    if ((candidate % divisor) == 0) return false;
                }
                return candidate > 1;
            }
            return candidate == 2;
        }
        static __device__ __forceinline__ int csharp2cuda_hash_get_prime(int min)
        {
            for (int i = 0; i < 72; i++)
            {
                int prime = csharp2cuda_hash_primes[i];
                if (prime >= min) return prime;
            }
            for (int i = (min | 1); i < 2147483647; i += 2)
            {
                if (csharp2cuda_hash_is_prime(i) && ((i - 1) % 101 != 0)) return i;
            }
            return min;
        }
        static __device__ __forceinline__ int csharp2cuda_hash_expand_prime(int old_size)
        {
            int new_size = (int)((unsigned int)old_size * 2u);
            if ((unsigned int)new_size > 0x7FFFFFC3u && 0x7FFFFFC3 > old_size)
            {
                return 0x7FFFFFC3;
            }
            return csharp2cuda_hash_get_prime(new_size);
        }
        """;

    public const string KeyTraitHelpers = """
        struct csharp2cuda_dict_string
        {
            const unsigned short* data;
            int length;
        };
        static __device__ __forceinline__ unsigned int csharp2cuda_hash_utf16_fixed_seed(const unsigned short* data, int length)
        {
            // Fixed deterministic seed where .NET uses a per-process randomized seed.
            // .NET Dictionary/HashSet iteration order does not depend on hash codes.
            unsigned int hash1 = (5381u << 16) + 5381u;
            unsigned int hash2 = hash1 ^ 0x9E3779B9u;
            if (data == nullptr || length <= 0)
            {
                return hash1 + (hash2 * 1566083941u);
            }
            int i = 0;
            while (i + 1 < length)
            {
                unsigned int pair1 = (unsigned int)data[i] | ((unsigned int)data[i + 1] << 16);
                hash1 = (((hash1 << 5) | (hash1 >> 27)) + hash1) ^ pair1;
                i += 2;
                if (i + 1 < length)
                {
                    unsigned int pair2 = (unsigned int)data[i] | ((unsigned int)data[i + 1] << 16);
                    hash2 = (((hash2 << 5) | (hash2 >> 27)) + hash2) ^ pair2;
                    i += 2;
                }
            }
            if (i < length)
            {
                hash1 = (((hash1 << 5) | (hash1 >> 27)) + hash1) ^ (unsigned int)data[i];
            }
            return hash1 + (hash2 * 1566083941u);
        }
        static __device__ __forceinline__ unsigned int csharp2cuda_char_hash(unsigned short value)
        {
            return (unsigned int)value | ((unsigned int)value << 16);
        }
        template <typename K>
        struct csharp2cuda_key_traits
        {
            static __device__ __forceinline__ unsigned int hash(K key) { return (unsigned int)key; }
            static __device__ __forceinline__ bool equals(K a, K b) { return a == b; }
        };
        template <>
        struct csharp2cuda_key_traits<int>
        {
            static __device__ __forceinline__ unsigned int hash(int key) { return (unsigned int)key; }
            static __device__ __forceinline__ bool equals(int a, int b) { return a == b; }
        };
        template <>
        struct csharp2cuda_key_traits<unsigned int>
        {
            static __device__ __forceinline__ unsigned int hash(unsigned int key) { return key; }
            static __device__ __forceinline__ bool equals(unsigned int a, unsigned int b) { return a == b; }
        };
        template <>
        struct csharp2cuda_key_traits<long long>
        {
            static __device__ __forceinline__ unsigned int hash(long long key)
            {
                unsigned long long u = (unsigned long long)key;
                return (unsigned int)u ^ (unsigned int)(u >> 32);
            }
            static __device__ __forceinline__ bool equals(long long a, long long b) { return a == b; }
        };
        template <>
        struct csharp2cuda_key_traits<unsigned long long>
        {
            static __device__ __forceinline__ unsigned int hash(unsigned long long key)
            {
                return (unsigned int)key ^ (unsigned int)(key >> 32);
            }
            static __device__ __forceinline__ bool equals(unsigned long long a, unsigned long long b) { return a == b; }
        };
        template <>
        struct csharp2cuda_key_traits<short>
        {
            static __device__ __forceinline__ unsigned int hash(short key) { return (unsigned int)(int)key; }
            static __device__ __forceinline__ bool equals(short a, short b) { return a == b; }
        };
        template <>
        struct csharp2cuda_key_traits<unsigned short>
        {
            static __device__ __forceinline__ unsigned int hash(unsigned short key) { return (unsigned int)key; }
            static __device__ __forceinline__ bool equals(unsigned short a, unsigned short b) { return a == b; }
        };
        template <>
        struct csharp2cuda_key_traits<unsigned char>
        {
            static __device__ __forceinline__ unsigned int hash(unsigned char key) { return (unsigned int)key; }
            static __device__ __forceinline__ bool equals(unsigned char a, unsigned char b) { return a == b; }
        };
        template <>
        struct csharp2cuda_key_traits<signed char>
        {
            static __device__ __forceinline__ unsigned int hash(signed char key) { return (unsigned int)(int)key; }
            static __device__ __forceinline__ bool equals(signed char a, signed char b) { return a == b; }
        };
        template <>
        struct csharp2cuda_key_traits<char16_t>
        {
            static __device__ __forceinline__ unsigned int hash(char16_t key) { return csharp2cuda_char_hash((unsigned short)key); }
            static __device__ __forceinline__ bool equals(char16_t a, char16_t b) { return a == b; }
        };
        template <>
        struct csharp2cuda_key_traits<bool>
        {
            static __device__ __forceinline__ unsigned int hash(bool key) { return key ? 1u : 0u; }
            static __device__ __forceinline__ bool equals(bool a, bool b) { return a == b; }
        };
        template <>
        struct csharp2cuda_key_traits<float>
        {
            static __device__ __forceinline__ unsigned int hash(float key)
            {
                unsigned int bits = (unsigned int)__float_as_int(key);
                if (((bits - 1u) & 0x7FFFFFFFu) >= 0x7F800000u)
                {
                    bits &= 0x7F800000u;
                }
                return bits;
            }
            static __device__ __forceinline__ bool equals(float a, float b)
            {
                return isnan(a) ? isnan(b) : (a == b);
            }
        };
        template <>
        struct csharp2cuda_key_traits<double>
        {
            static __device__ __forceinline__ unsigned int hash(double key)
            {
                unsigned long long bits = (unsigned long long)__double_as_longlong(key);
                if (((bits - 1ull) & 0x7FFFFFFFFFFFFFFFull) >= 0x7FF0000000000000ull)
                {
                    bits &= 0x7FF0000000000000ull;
                }
                return (unsigned int)bits ^ (unsigned int)(bits >> 32);
            }
            static __device__ __forceinline__ bool equals(double a, double b)
            {
                return isnan(a) ? isnan(b) : (a == b);
            }
        };
        template <>
        struct csharp2cuda_key_traits<csharp2cuda_dict_string>
        {
            static __device__ __forceinline__ unsigned int hash(csharp2cuda_dict_string key)
            {
                return csharp2cuda_hash_utf16_fixed_seed(key.data, key.length);
            }
            static __device__ __forceinline__ bool equals(csharp2cuda_dict_string a, csharp2cuda_dict_string b)
            {
                if (a.length != b.length) return false;
                if (a.data == b.data) return true;
                if (a.data == nullptr || b.data == nullptr) return a.length == 0;
                for (int i = 0; i < a.length; i++)
                {
                    if (a.data[i] != b.data[i]) return false;
                }
                return true;
            }
        };
        """;

    public const string DictionaryHelpers = """
        template <typename K, typename V>
        struct csharp2cuda_dict_entry
        {
            unsigned int hash_code;
            int next;
            K key;
            V value;
        };
        template <typename K, typename V>
        struct csharp2cuda_dict
        {
            int* buckets;
            csharp2cuda_dict_entry<K, V>* entries;
            int bucket_count;
            int count;
            int free_list;
            int free_count;
        };
        template <typename K, typename V>
        static __device__ __forceinline__ int csharp2cuda_dict_count(const csharp2cuda_dict<K, V>* dict)
        {
            return dict == nullptr ? 0 : (dict->count - dict->free_count);
        }
        template <typename K, typename V>
        static __device__ __forceinline__ bool csharp2cuda_dict_initialize(csharp2cuda_dict<K, V>* dict, int capacity, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int oom_code)
        {
            int size = csharp2cuda_hash_get_prime(capacity);
            int* buckets = csharp2cuda_new<int>(memory, memory_length, memory_used, size, error, oom_code);
            if (buckets == nullptr) return false;
            csharp2cuda_dict_entry<K, V>* entries = csharp2cuda_new<csharp2cuda_dict_entry<K, V>>(memory, memory_length, memory_used, size, error, oom_code);
            if (entries == nullptr) return false;
            dict->buckets = buckets;
            dict->entries = entries;
            dict->bucket_count = size;
            dict->count = 0;
            dict->free_list = -1;
            dict->free_count = 0;
            return true;
        }
        template <typename K, typename V>
        static __device__ __forceinline__ csharp2cuda_dict<K, V> csharp2cuda_dict_with_capacity(int capacity, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int neg_code, int oom_code)
        {
            csharp2cuda_dict<K, V> dict = {};
            dict.free_list = -1;
            if (capacity < 0) { csharp2cuda_throw(error, neg_code); return dict; }
            if (capacity > 0)
            {
                csharp2cuda_dict_initialize(&dict, capacity, memory, memory_length, memory_used, error, oom_code);
            }
            return dict;
        }
        template <typename K, typename V>
        static __device__ __forceinline__ bool csharp2cuda_dict_resize(csharp2cuda_dict<K, V>* dict, int new_size, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int oom_code)
        {
            int* new_buckets = csharp2cuda_new<int>(memory, memory_length, memory_used, new_size, error, oom_code);
            if (new_buckets == nullptr) return false;
            csharp2cuda_dict_entry<K, V>* new_entries = csharp2cuda_new<csharp2cuda_dict_entry<K, V>>(memory, memory_length, memory_used, new_size, error, oom_code);
            if (new_entries == nullptr) return false;
            int count = dict->count;
            for (int i = 0; i < count; i++)
            {
                new_entries[i] = dict->entries[i];
            }
            for (int i = 0; i < count; i++)
            {
                if (new_entries[i].next >= -1)
                {
                    int bucket = (int)(new_entries[i].hash_code % (unsigned int)new_size);
                    new_entries[i].next = new_buckets[bucket] - 1;
                    new_buckets[bucket] = i + 1;
                }
            }
            dict->buckets = new_buckets;
            dict->entries = new_entries;
            dict->bucket_count = new_size;
            return true;
        }
        template <typename K, typename V>
        static __device__ __forceinline__ int csharp2cuda_dict_find_entry(const csharp2cuda_dict<K, V>* dict, K key)
        {
            if (dict == nullptr || dict->buckets == nullptr || dict->bucket_count <= 0) return -1;
            unsigned int hash_code = csharp2cuda_key_traits<K>::hash(key);
            int bucket = (int)(hash_code % (unsigned int)dict->bucket_count);
            for (int i = dict->buckets[bucket] - 1; i >= 0; i = dict->entries[i].next)
            {
                if (dict->entries[i].hash_code == hash_code && csharp2cuda_key_traits<K>::equals(dict->entries[i].key, key))
                {
                    return i;
                }
            }
            return -1;
        }
        template <typename K, typename V>
        static __device__ __forceinline__ bool csharp2cuda_dict_try_insert(csharp2cuda_dict<K, V>* dict, K key, V value, int behavior, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int dup_code, int oom_code)
        {
            if (dict->buckets == nullptr)
            {
                if (!csharp2cuda_dict_initialize(dict, 0, memory, memory_length, memory_used, error, oom_code)) return false;
            }
            unsigned int hash_code = csharp2cuda_key_traits<K>::hash(key);
            int bucket = (int)(hash_code % (unsigned int)dict->bucket_count);
            for (int i = dict->buckets[bucket] - 1; i >= 0; i = dict->entries[i].next)
            {
                if (dict->entries[i].hash_code == hash_code && csharp2cuda_key_traits<K>::equals(dict->entries[i].key, key))
                {
                    if (behavior == 1)
                    {
                        dict->entries[i].value = value;
                        return true;
                    }
                    if (behavior == 2)
                    {
                        csharp2cuda_throw(error, dup_code);
                    }
                    return false;
                }
            }
            int index;
            if (dict->free_count > 0)
            {
                index = dict->free_list;
                dict->free_list = -3 - dict->entries[index].next;
                dict->free_count--;
            }
            else
            {
                int count = dict->count;
                if (count == dict->bucket_count)
                {
                    int new_size = csharp2cuda_hash_expand_prime(count);
                    if (new_size <= dict->bucket_count) { csharp2cuda_throw(error, oom_code); return false; }
                    if (!csharp2cuda_dict_resize(dict, new_size, memory, memory_length, memory_used, error, oom_code)) return false;
                    bucket = (int)(hash_code % (unsigned int)dict->bucket_count);
                }
                index = count;
                dict->count = count + 1;
            }
            dict->entries[index].hash_code = hash_code;
            dict->entries[index].next = dict->buckets[bucket] - 1;
            dict->entries[index].key = key;
            dict->entries[index].value = value;
            dict->buckets[bucket] = index + 1;
            return true;
        }
        template <typename K, typename V>
        static __device__ __forceinline__ bool csharp2cuda_dict_try_add(csharp2cuda_dict<K, V>* dict, K key, V value, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int oom_code)
        {
            return csharp2cuda_dict_try_insert(dict, key, value, 0, memory, memory_length, memory_used, error, 0, oom_code);
        }
        template <typename K, typename V>
        static __device__ __forceinline__ void csharp2cuda_dict_add(csharp2cuda_dict<K, V>* dict, K key, V value, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int dup_code, int oom_code)
        {
            csharp2cuda_dict_try_insert(dict, key, value, 2, memory, memory_length, memory_used, error, dup_code, oom_code);
        }
        template <typename K, typename V>
        static __device__ __forceinline__ void csharp2cuda_dict_set(csharp2cuda_dict<K, V>* dict, K key, V value, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int oom_code)
        {
            csharp2cuda_dict_try_insert(dict, key, value, 1, memory, memory_length, memory_used, error, 0, oom_code);
        }
        template <typename K, typename V>
        static __device__ __forceinline__ bool csharp2cuda_dict_try_get_value(const csharp2cuda_dict<K, V>* dict, K key, V* value_out)
        {
            int idx = csharp2cuda_dict_find_entry(dict, key);
            if (idx >= 0)
            {
                *value_out = dict->entries[idx].value;
                return true;
            }
            *value_out = {};
            return false;
        }
        template <typename K, typename V>
        static __device__ __forceinline__ bool csharp2cuda_dict_contains_key(const csharp2cuda_dict<K, V>* dict, K key)
        {
            return csharp2cuda_dict_find_entry(dict, key) >= 0;
        }
        template <typename K, typename V>
        static __device__ __forceinline__ V csharp2cuda_dict_get(const csharp2cuda_dict<K, V>* dict, K key, csharp2cuda_error* error, int not_found_code)
        {
            int idx = csharp2cuda_dict_find_entry(dict, key);
            if (idx >= 0) return dict->entries[idx].value;
            csharp2cuda_throw(error, not_found_code);
            V empty = {};
            return empty;
        }
        template <typename K, typename V>
        static __device__ __forceinline__ bool csharp2cuda_dict_remove(csharp2cuda_dict<K, V>* dict, K key, V* value_out = nullptr)
        {
            if (dict == nullptr || dict->buckets == nullptr || dict->bucket_count <= 0)
            {
                if (value_out != nullptr) *value_out = {};
                return false;
            }
            unsigned int hash_code = csharp2cuda_key_traits<K>::hash(key);
            int bucket = (int)(hash_code % (unsigned int)dict->bucket_count);
            int last = -1;
            for (int i = dict->buckets[bucket] - 1; i >= 0; last = i, i = dict->entries[i].next)
            {
                if (dict->entries[i].hash_code == hash_code && csharp2cuda_key_traits<K>::equals(dict->entries[i].key, key))
                {
                    if (last < 0) dict->buckets[bucket] = dict->entries[i].next + 1;
                    else dict->entries[last].next = dict->entries[i].next;
                    if (value_out != nullptr) *value_out = dict->entries[i].value;
                    dict->entries[i].next = -3 - dict->free_list;
                    dict->entries[i].key = {};
                    dict->entries[i].value = {};
                    dict->free_list = i;
                    dict->free_count++;
                    return true;
                }
            }
            if (value_out != nullptr) *value_out = {};
            return false;
        }
        template <typename K, typename V>
        static __device__ __forceinline__ void csharp2cuda_dict_clear(csharp2cuda_dict<K, V>* dict)
        {
            if (dict == nullptr || dict->count <= 0) return;
            for (int i = 0; i < dict->bucket_count; i++) dict->buckets[i] = 0;
            for (int i = 0; i < dict->count; i++) dict->entries[i] = {};
            dict->count = 0;
            dict->free_list = -1;
            dict->free_count = 0;
        }
        template <typename K, typename V>
        static __device__ __forceinline__ int csharp2cuda_dict_next_live_index(const csharp2cuda_dict<K, V>* dict, int index)
        {
            if (dict == nullptr || dict->entries == nullptr) return -1;
            for (int i = index; i < dict->count; i++)
            {
                if (dict->entries[i].next >= -1) return i;
            }
            return -1;
        }
        """;

    public const string HashSetHelpers = """
        template <typename T>
        struct csharp2cuda_hashset_entry
        {
            unsigned int hash_code;
            int next;
            T value;
        };
        template <typename T>
        struct csharp2cuda_hashset
        {
            int* buckets;
            csharp2cuda_hashset_entry<T>* entries;
            int bucket_count;
            int count;
            int free_list;
            int free_count;
        };
        template <typename T>
        static __device__ __forceinline__ int csharp2cuda_hashset_count(const csharp2cuda_hashset<T>* set)
        {
            return set == nullptr ? 0 : (set->count - set->free_count);
        }
        template <typename T>
        static __device__ __forceinline__ bool csharp2cuda_hashset_initialize(csharp2cuda_hashset<T>* set, int capacity, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int oom_code)
        {
            int size = csharp2cuda_hash_get_prime(capacity);
            int* buckets = csharp2cuda_new<int>(memory, memory_length, memory_used, size, error, oom_code);
            if (buckets == nullptr) return false;
            csharp2cuda_hashset_entry<T>* entries = csharp2cuda_new<csharp2cuda_hashset_entry<T>>(memory, memory_length, memory_used, size, error, oom_code);
            if (entries == nullptr) return false;
            set->buckets = buckets;
            set->entries = entries;
            set->bucket_count = size;
            set->count = 0;
            set->free_list = -1;
            set->free_count = 0;
            return true;
        }
        template <typename T>
        static __device__ __forceinline__ csharp2cuda_hashset<T> csharp2cuda_hashset_with_capacity(int capacity, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int neg_code, int oom_code)
        {
            csharp2cuda_hashset<T> set = {};
            set.free_list = -1;
            if (capacity < 0) { csharp2cuda_throw(error, neg_code); return set; }
            if (capacity > 0)
            {
                csharp2cuda_hashset_initialize(&set, capacity, memory, memory_length, memory_used, error, oom_code);
            }
            return set;
        }
        template <typename T>
        static __device__ __forceinline__ bool csharp2cuda_hashset_resize(csharp2cuda_hashset<T>* set, int new_size, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int oom_code)
        {
            int* new_buckets = csharp2cuda_new<int>(memory, memory_length, memory_used, new_size, error, oom_code);
            if (new_buckets == nullptr) return false;
            csharp2cuda_hashset_entry<T>* new_entries = csharp2cuda_new<csharp2cuda_hashset_entry<T>>(memory, memory_length, memory_used, new_size, error, oom_code);
            if (new_entries == nullptr) return false;
            int count = set->count;
            for (int i = 0; i < count; i++)
            {
                new_entries[i] = set->entries[i];
            }
            for (int i = 0; i < count; i++)
            {
                if (new_entries[i].next >= -1)
                {
                    int bucket = (int)(new_entries[i].hash_code % (unsigned int)new_size);
                    new_entries[i].next = new_buckets[bucket] - 1;
                    new_buckets[bucket] = i + 1;
                }
            }
            set->buckets = new_buckets;
            set->entries = new_entries;
            set->bucket_count = new_size;
            return true;
        }
        template <typename T>
        static __device__ __forceinline__ bool csharp2cuda_hashset_contains(const csharp2cuda_hashset<T>* set, T value)
        {
            if (set == nullptr || set->buckets == nullptr || set->bucket_count <= 0) return false;
            unsigned int hash_code = csharp2cuda_key_traits<T>::hash(value);
            int bucket = (int)(hash_code % (unsigned int)set->bucket_count);
            for (int i = set->buckets[bucket] - 1; i >= 0; i = set->entries[i].next)
            {
                if (set->entries[i].hash_code == hash_code && csharp2cuda_key_traits<T>::equals(set->entries[i].value, value))
                {
                    return true;
                }
            }
            return false;
        }
        template <typename T>
        static __device__ __forceinline__ bool csharp2cuda_hashset_add(csharp2cuda_hashset<T>* set, T value, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int oom_code)
        {
            if (set->buckets == nullptr)
            {
                if (!csharp2cuda_hashset_initialize(set, 0, memory, memory_length, memory_used, error, oom_code)) return false;
            }
            unsigned int hash_code = csharp2cuda_key_traits<T>::hash(value);
            int bucket = (int)(hash_code % (unsigned int)set->bucket_count);
            for (int i = set->buckets[bucket] - 1; i >= 0; i = set->entries[i].next)
            {
                if (set->entries[i].hash_code == hash_code && csharp2cuda_key_traits<T>::equals(set->entries[i].value, value))
                {
                    return false;
                }
            }
            int index;
            if (set->free_count > 0)
            {
                index = set->free_list;
                set->free_list = -3 - set->entries[index].next;
                set->free_count--;
            }
            else
            {
                int count = set->count;
                if (count == set->bucket_count)
                {
                    int new_size = csharp2cuda_hash_expand_prime(count);
                    if (new_size <= set->bucket_count) { csharp2cuda_throw(error, oom_code); return false; }
                    if (!csharp2cuda_hashset_resize(set, new_size, memory, memory_length, memory_used, error, oom_code)) return false;
                    bucket = (int)(hash_code % (unsigned int)set->bucket_count);
                }
                index = count;
                set->count = count + 1;
            }
            set->entries[index].hash_code = hash_code;
            set->entries[index].next = set->buckets[bucket] - 1;
            set->entries[index].value = value;
            set->buckets[bucket] = index + 1;
            return true;
        }
        template <typename T>
        static __device__ __forceinline__ bool csharp2cuda_hashset_remove(csharp2cuda_hashset<T>* set, T value)
        {
            if (set == nullptr || set->buckets == nullptr || set->bucket_count <= 0) return false;
            unsigned int hash_code = csharp2cuda_key_traits<T>::hash(value);
            int bucket = (int)(hash_code % (unsigned int)set->bucket_count);
            int last = -1;
            for (int i = set->buckets[bucket] - 1; i >= 0; last = i, i = set->entries[i].next)
            {
                if (set->entries[i].hash_code == hash_code && csharp2cuda_key_traits<T>::equals(set->entries[i].value, value))
                {
                    if (last < 0) set->buckets[bucket] = set->entries[i].next + 1;
                    else set->entries[last].next = set->entries[i].next;
                    set->entries[i].next = -3 - set->free_list;
                    set->entries[i].value = {};
                    set->free_list = i;
                    set->free_count++;
                    return true;
                }
            }
            return false;
        }
        template <typename T>
        static __device__ __forceinline__ void csharp2cuda_hashset_clear(csharp2cuda_hashset<T>* set)
        {
            if (set == nullptr || set->count <= 0) return;
            for (int i = 0; i < set->bucket_count; i++) set->buckets[i] = 0;
            for (int i = 0; i < set->count; i++) set->entries[i] = {};
            set->count = 0;
            set->free_list = -1;
            set->free_count = 0;
        }
        template <typename T>
        static __device__ __forceinline__ int csharp2cuda_hashset_next_live_index(const csharp2cuda_hashset<T>* set, int index)
        {
            if (set == nullptr || set->entries == nullptr) return -1;
            for (int i = index; i < set->count; i++)
            {
                if (set->entries[i].next >= -1) return i;
            }
            return -1;
        }
        """;

    public static string EmitRequestedHelpers(
        bool includeDictionary,
        bool includeHashSet,
        string newLine = "\n")
    {
        ArgumentNullException.ThrowIfNull(newLine);

        if (!includeDictionary && !includeHashSet)
            return string.Empty;

        var component = (includeDictionary, includeHashSet) switch
        {
            (true, true) => "Dictionary<TKey, TValue> and HashSet<T>",
            (true, false) => "Dictionary<TKey, TValue>",
            _ => "HashSet<T>"
        };
        var builder = new StringBuilder();
        builder.Append(DotNetMitLicenseNotice.FormatSectionHeader(component, newLine));
        builder.Append(newLine).Append(newLine);
        builder.Append(DotNetMitLicenseNotice.NormalizeNewLines(HashPrimeHelpers, newLine));
        builder.Append(newLine).Append(newLine);
        builder.Append(DotNetMitLicenseNotice.NormalizeNewLines(KeyTraitHelpers, newLine));
        if (includeDictionary)
        {
            builder.Append(newLine).Append(newLine);
            builder.Append(DotNetMitLicenseNotice.NormalizeNewLines(DictionaryHelpers, newLine));
        }

        if (includeHashSet)
        {
            builder.Append(newLine).Append(newLine);
            builder.Append(DotNetMitLicenseNotice.NormalizeNewLines(HashSetHelpers, newLine));
        }

        return builder.ToString();
    }

    public static int GetPrime(int min)
    {
        foreach (var prime in Primes)
        {
            if (prime >= min)
                return prime;
        }

        for (var i = min | 1; i < int.MaxValue; i += 2)
        {
            if (IsPrime(i) && (i - 1) % 101 != 0)
                return i;
        }

        return min;
    }

    public static int ExpandPrime(int oldSize)
    {
        var newSize = unchecked(2 * oldSize);
        if ((uint)newSize > MaxPrimeArrayLength && MaxPrimeArrayLength > oldSize)
            return MaxPrimeArrayLength;
        return GetPrime(newSize);
    }

    public static uint HashSingle(float value)
    {
        unchecked
        {
            var bits = BitConverter.SingleToUInt32Bits(value);
            if (((bits - 1u) & 0x7FFFFFFFu) >= 0x7F800000u)
                bits &= 0x7F800000u;
            return bits;
        }
    }

    public static uint HashDouble(double value)
    {
        unchecked
        {
            var bits = BitConverter.DoubleToUInt64Bits(value);
            if (((bits - 1ul) & 0x7FFFFFFFFFFFFFFFul) >= 0x7FF0000000000000ul)
                bits &= 0x7FF0000000000000ul;
            return (uint)bits ^ (uint)(bits >> 32);
        }
    }

    public static uint HashUtf16FixedSeed(ReadOnlySpan<char> text)
    {
        unchecked
        {
            var hash1 = (5381u << 16) + 5381u;
            var hash2 = hash1 ^ FixedStringHashSeed;
            var i = 0;
            while (i + 1 < text.Length)
            {
                var pair1 = text[i] | ((uint)text[i + 1] << 16);
                hash1 = (((hash1 << 5) | (hash1 >> 27)) + hash1) ^ pair1;
                i += 2;
                if (i + 1 < text.Length)
                {
                    var pair2 = text[i] | ((uint)text[i + 1] << 16);
                    hash2 = (((hash2 << 5) | (hash2 >> 27)) + hash2) ^ pair2;
                    i += 2;
                }
            }

            if (i < text.Length)
                hash1 = (((hash1 << 5) | (hash1 >> 27)) + hash1) ^ text[i];

            return hash1 + (hash2 * 1566083941u);
        }
    }

    private static bool IsPrime(int candidate)
    {
        if ((candidate & 1) == 0)
            return candidate == 2;
        for (var divisor = 3; (long)divisor * divisor <= candidate; divisor += 2)
        {
            if (candidate % divisor == 0)
                return false;
        }

        return candidate > 1;
    }
}
